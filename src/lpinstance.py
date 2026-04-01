from __future__ import annotations

from typing import Optional

import numpy as np
from ortools.linear_solver.python import model_builder


class LPInstance:
    # Problem parameters
    numCustomers: int  # the number of customers
    numFacilities: int  # the number of facilities
    allocCostCF: np.ndarray  # allocCostCF[c][f] is the service cost paid each time customer c is served by facility f
    demandC: np.ndarray  # demandC[c] is the demand of customer c
    openingCostF: np.ndarray  # openingCostF[f] is the opening cost of facility f
    capacityF: np.ndarray  # capacityF[f] is the capacity of facility f
    numMaxVehiclePerFacility: int  # maximum number of vehicles to use at an open facility
    truckDistLimit: float  # total driving distance limit for trucks
    truckUsageCost: float  # fixed usage cost paid if a truck is used
    distanceCF: np.ndarray  # distanceCF[c][f] is the roundtrip distance between customer c and facility f

    def __init__(self, filename: str):
        self.load_from_file(filename)
        self.solver: model_builder.Solver = model_builder.Solver('SCIP')
        self.model = model_builder.Model()
        self.solution = None
        self.objective_value = None

    def solve(self):
        """
        y[f] in [0,1] - facility f is open
        x[c][f] in [0,1]  - fraction of customer c assigned to facilit
        n[f] >= 0 - number of vehicles used at facility f

        want to minimize sum_f openingCostF[f]*y[f] + sum_{c,f} allocCostCF[c][f]*x[c][f] + sum_f truckUsageCost*n[f]
        """
        C = range(self.numCustomers)
        F = range(self.numFacilities)

        # PREPROCESSING
        # if a truck can't even make a single round-trip to customer c from facility f, we can assign x[c][f] to zero
        x_ub = np.where(self.distanceCF <= self.truckDistLimit, 1.0, 0.0)  # shape (C, F)

        # max vehicles needed is min(numCustomers, total_distance/limit)
        max_total_dist = self.distanceCF.sum(axis=0)  
        n_ub = np.minimum(float(self.numMaxVehiclePerFacility), np.ceil(max_total_dist / self.truckDistLimit))

        # variables
        y = [self.model.new_num_var(0.0, 1.0, f"y_{f}") for f in F]
        x = [[self.model.new_num_var(0.0, float(x_ub[c, f]), f"x_{c}_{f}") for f in F] for c in C]
        n = [self.model.new_num_var(0.0, float(n_ub[f]), f"n_{f}") for f in F]

        # total capacity across open facilities must cover all demand
        # we can get this from first two constraints but its better to give to the solver explicitly so it doesn't need to explore
        total_demand = float(self.demandC.sum())
        self.model.add(sum(self.capacityF[f] * y[f] for f in F) >= total_demand)

        # Constraints
        for c in C:
            # each customer must be served across all facilities
            self.model.add(sum(x[c][f] for f in F) == 1.0)

        for f in F:
            # total demand assigned cannot exceed capacity * y[f]
            self.model.add(
                sum(self.demandC[c] * x[c][f] for c in C) <= self.capacityF[f] * y[f]
            )
            # total round-trip distance must be leq n[f] vehicles
            self.model.add(
                sum(self.distanceCF[c][f] * x[c][f] for c in C) <= self.truckDistLimit * n[f]
            )
            # vehicles can only be used from open facilities
            self.model.add(n[f] <= self.numMaxVehiclePerFacility * y[f])

        for c in C:
            for f in F:
                # can't shop at a closed store
                self.model.add(x[c][f] <= y[f])

        # Objective
        obj = (sum(self.openingCostF[f] * y[f] for f in F) + sum(self.allocCostCF[c][f] * x[c][f] for c in C for f in F)+ sum(self.truckUsageCost * n[f] for f in F))
        self.model.minimize(obj)

        # Solve
        self.solution = self.solver.solve(self.model)
        if self.solution == model_builder.SolveStatus.OPTIMAL:
            self.objective_value = self.solver.objective_value
        else:
            print(f"Solver status: {self.solution}")
            self.objective_value = -1

    def load_from_file(self, filename: str):
        try:
            with open(filename, "r") as fl:
                numCustomers, numFacilities = [int(i) for i in fl.readline().split()]
                numMaxVehiclePerFacility = numCustomers
                print(
                    f"numCustomers: {numCustomers} numFacilities: {numFacilities} numVehicle: {numMaxVehiclePerFacility}")
                allocCostCF = np.zeros((numCustomers, numFacilities))

                allocCostraw = [float(i) for i in fl.readline().split()]
                index = 0
                for i in range(numCustomers):
                    for j in range(numFacilities):
                        allocCostCF[i, j] = allocCostraw[index]
                        index += 1

                demandC = np.array([float(i) for i in fl.readline().split()])
                openingCostF = np.array([float(i) for i in fl.readline().split()])
                capacityF = np.array([float(i) for i in fl.readline().split()])
                truckDistLimit, truckUsageCost = [float(i) for i in fl.readline().split()]

                distanceCF = np.zeros((numCustomers, numFacilities))
                distanceCFraw = [float(i) for i in fl.readline().split()]
                index = 0
                for i in range(numCustomers):
                    for j in range(numFacilities):
                        distanceCF[i, j] = distanceCFraw[index]
                        index += 1

                self.numCustomers = numCustomers
                self.numFacilities = numFacilities
                self.allocCostCF = allocCostCF
                self.demandC = demandC
                self.openingCostF = openingCostF
                self.capacityF = capacityF
                self.numMaxVehiclePerFacility = numMaxVehiclePerFacility
                self.truckDistLimit = truckDistLimit
                self.truckUsageCost = truckUsageCost
                self.distanceCF = distanceCF
        except Exception as e:
            print(f"Could not read problem instance file due to error: {e}")
            return None
