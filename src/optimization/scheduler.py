"""
Advanced Staff Scheduling Optimization Engine

This module provides sophisticated optimization capabilities for staff scheduling
with fairness constraints, advanced modeling, and business rule enforcement.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import cvxpy as cp
import numpy as np
import pandas as pd
from pulp import LpMaximize, LpMinimize, LpProblem, LpStatus, LpVariable, lpSum, value

from data.workforce import Employee, SchedulingConfig, Shift

logger = logging.getLogger(__name__)


class SchedulingOptimizer:
    """
    Advanced staff scheduling optimizer with multiple objective functions and constraints.
    
    Supports:
    - Multiple optimization objectives (cost, coverage, fairness)
    - Complex constraints (rest periods, consecutive hours, preferences)
    - Fairness metrics and bias detection
    - Business rule enforcement
    """
    
    def __init__(self, config: SchedulingConfig):
        """
        Initialize the scheduling optimizer.
        
        Args:
            config: Scheduling configuration parameters
        """
        self.config = config
        self.solution = None
        self.objective_value = None
        self.solve_time = None
        self.status = None
        
    def optimize_cvxpy(
        self,
        employees: List[Employee],
        shifts: List[Shift],
        planning_horizon: int = 7
    ) -> Dict[str, Any]:
        """
        Optimize staff scheduling using CVXPY for advanced constraints.
        
        Args:
            employees: List of available employees
            shifts: List of shifts to schedule
            planning_horizon: Number of days to plan ahead
            
        Returns:
            Dictionary containing optimization results
        """
        logger.info(f"Starting CVXPY optimization with {len(employees)} employees and {len(shifts)} shifts")
        
        n_employees = len(employees)
        n_shifts = len(shifts)
        n_days = planning_horizon
        
        # Decision variables: x[i,j,k] = 1 if employee i works shift j on day k
        x = cp.Variable((n_employees, n_shifts, n_days), boolean=True)
        
        # Objective function components
        cost_objective = 0
        coverage_objective = 0
        fairness_objective = 0
        
        # Cost minimization (primary objective)
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    shift_duration = self._get_shift_duration(shift)
                    cost_objective += emp.hourly_wage * shift_duration * x[i, j, k]
        
        # Coverage maximization (secondary objective)
        for j, shift in enumerate(shifts):
            for k in range(n_days):
                coverage_objective += cp.sum(x[:, j, k]) * shift.priority
        
        # Fairness objective (workload balancing)
        total_hours = []
        for i, emp in enumerate(employees):
            emp_hours = 0
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    emp_hours += self._get_shift_duration(shift) * x[i, j, k]
            total_hours.append(emp_hours)
        
        # Minimize variance in workload distribution
        if len(total_hours) > 1:
            mean_hours = cp.sum(total_hours) / n_employees
            fairness_objective = cp.sum([(h - mean_hours) ** 2 for h in total_hours])
        
        # Combined objective
        objective = (
            cost_objective + 
            self.config.fairness_weight * fairness_objective -
            0.1 * coverage_objective  # Negative because we want to maximize coverage
        )
        
        # Constraints
        constraints = []
        
        # 1. Each shift must have minimum required employees
        for j, shift in enumerate(shifts):
            for k in range(n_days):
                constraints.append(
                    cp.sum(x[:, j, k]) >= shift.min_employees
                )
                constraints.append(
                    cp.sum(x[:, j, k]) <= shift.max_employees
                )
        
        # 2. Employee availability constraints
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    if not self._is_employee_available(emp, shift, k):
                        constraints.append(x[i, j, k] == 0)
        
        # 3. Skill requirements
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                if not self._has_required_skills(emp, shift):
                    for k in range(n_days):
                        constraints.append(x[i, j, k] == 0)
        
        # 4. Maximum hours per week constraint
        for i, emp in enumerate(employees):
            weekly_hours = 0
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    weekly_hours += self._get_shift_duration(shift) * x[i, j, k]
            constraints.append(weekly_hours <= emp.max_hours_per_week)
            constraints.append(weekly_hours >= emp.min_hours_per_week)
        
        # 5. Rest period constraints
        for i, emp in enumerate(employees):
            for k in range(n_days - 1):
                for j1, shift1 in enumerate(shifts):
                    for j2, shift2 in enumerate(shifts):
                        if self._violates_rest_period(shift1, shift2):
                            constraints.append(x[i, j1, k] + x[i, j2, k + 1] <= 1)
        
        # 6. Maximum consecutive hours constraint
        for i, emp in enumerate(employees):
            for k in range(n_days):
                consecutive_hours = 0
                for j, shift in enumerate(shifts):
                    consecutive_hours += self._get_shift_duration(shift) * x[i, j, k]
                constraints.append(consecutive_hours <= self.config.max_consecutive_hours)
        
        # Solve the problem
        problem = cp.Problem(cp.Minimize(objective), constraints)
        
        try:
            import time
            start_time = time.time()
            problem.solve(solver=cp.ECOS, max_iters=10000)
            self.solve_time = time.time() - start_time
            
            if problem.status == cp.OPTIMAL:
                self.status = "OPTIMAL"
                self.objective_value = problem.value
                self.solution = x.value
                
                logger.info(f"Optimization completed successfully in {self.solve_time:.2f}s")
                logger.info(f"Objective value: {self.objective_value:.2f}")
                
                return self._format_results(employees, shifts, n_days)
            else:
                logger.error(f"Optimization failed with status: {problem.status}")
                return {"status": "FAILED", "message": problem.status}
                
        except Exception as e:
            logger.error(f"Optimization error: {str(e)}")
            return {"status": "ERROR", "message": str(e)}
    
    def optimize_pulp(
        self,
        employees: List[Employee],
        shifts: List[Shift],
        planning_horizon: int = 7
    ) -> Dict[str, Any]:
        """
        Optimize staff scheduling using PuLP (alternative solver).
        
        Args:
            employees: List of available employees
            shifts: List of shifts to schedule
            planning_horizon: Number of days to plan ahead
            
        Returns:
            Dictionary containing optimization results
        """
        logger.info(f"Starting PuLP optimization with {len(employees)} employees and {len(shifts)} shifts")
        
        n_employees = len(employees)
        n_shifts = len(shifts)
        n_days = planning_horizon
        
        # Create the problem
        prob = LpProblem("StaffScheduling", LpMinimize)
        
        # Decision variables
        x = {}
        for i in range(n_employees):
            for j in range(n_shifts):
                for k in range(n_days):
                    x[i, j, k] = LpVariable(f"x_{i}_{j}_{k}", cat='Binary')
        
        # Objective function: minimize total cost
        objective = 0
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    shift_duration = self._get_shift_duration(shift)
                    objective += emp.hourly_wage * shift_duration * x[i, j, k]
        
        prob += objective
        
        # Constraints
        # 1. Each shift must have minimum required employees
        for j, shift in enumerate(shifts):
            for k in range(n_days):
                prob += lpSum([x[i, j, k] for i in range(n_employees)]) >= shift.min_employees
                prob += lpSum([x[i, j, k] for i in range(n_employees)]) <= shift.max_employees
        
        # 2. Employee availability constraints
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    if not self._is_employee_available(emp, shift, k):
                        prob += x[i, j, k] == 0
        
        # 3. Skill requirements
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                if not self._has_required_skills(emp, shift):
                    for k in range(n_days):
                        prob += x[i, j, k] == 0
        
        # 4. Maximum hours per week constraint
        for i, emp in enumerate(employees):
            weekly_hours = lpSum([
                self._get_shift_duration(shifts[j]) * x[i, j, k]
                for j in range(n_shifts) for k in range(n_days)
            ])
            prob += weekly_hours <= emp.max_hours_per_week
            prob += weekly_hours >= emp.min_hours_per_week
        
        # Solve the problem
        try:
            import time
            start_time = time.time()
            prob.solve()
            self.solve_time = time.time() - start_time
            
            if LpStatus[prob.status] == "Optimal":
                self.status = "OPTIMAL"
                self.objective_value = value(prob.objective)
                
                # Extract solution
                solution = np.zeros((n_employees, n_shifts, n_days))
                for i in range(n_employees):
                    for j in range(n_shifts):
                        for k in range(n_days):
                            solution[i, j, k] = x[i, j, k].varValue
                
                self.solution = solution
                
                logger.info(f"Optimization completed successfully in {self.solve_time:.2f}s")
                logger.info(f"Objective value: {self.objective_value:.2f}")
                
                return self._format_results(employees, shifts, n_days)
            else:
                logger.error(f"Optimization failed with status: {LpStatus[prob.status]}")
                return {"status": "FAILED", "message": LpStatus[prob.status]}
                
        except Exception as e:
            logger.error(f"Optimization error: {str(e)}")
            return {"status": "ERROR", "message": str(e)}
    
    def _get_shift_duration(self, shift: Shift) -> float:
        """Calculate shift duration in hours."""
        if shift.end_time > shift.start_time:
            return shift.end_time - shift.start_time
        else:  # Overnight shift
            return 24 - shift.start_time + shift.end_time
    
    def _is_employee_available(self, employee: Employee, shift: Shift, day: int) -> bool:
        """Check if employee is available for a specific shift on a given day."""
        day_str = str(day % 7)  # Convert to day of week
        
        if day_str not in employee.availability:
            return False
        
        available_hours = employee.availability[day_str]
        
        # Check if shift hours overlap with availability
        shift_hours = list(range(shift.start_time, shift.end_time + 1))
        if shift.end_time < shift.start_time:  # Overnight shift
            shift_hours = list(range(shift.start_time, 24)) + list(range(0, shift.end_time + 1))
        
        return any(hour in available_hours for hour in shift_hours)
    
    def _has_required_skills(self, employee: Employee, shift: Shift) -> bool:
        """Check if employee has all required skills for a shift."""
        return all(skill in employee.skills for skill in shift.required_skills)
    
    def _violates_rest_period(self, shift1: Shift, shift2: Shift) -> bool:
        """Check if two consecutive shifts violate rest period requirements."""
        # Simplified: check if shifts are too close in time
        gap_hours = abs(shift2.start_time - shift1.end_time)
        return gap_hours < self.config.min_rest_hours
    
    def _format_results(
        self, 
        employees: List[Employee], 
        shifts: List[Shift], 
        n_days: int
    ) -> Dict[str, Any]:
        """Format optimization results into a structured dictionary."""
        if self.solution is None:
            return {"status": "NO_SOLUTION"}
        
        # Create schedule matrix
        schedule_data = []
        for i, emp in enumerate(employees):
            for j, shift in enumerate(shifts):
                for k in range(n_days):
                    if self.solution[i, j, k] > 0.5:  # Binary threshold
                        schedule_data.append({
                            "employee_id": emp.employee_id,
                            "employee_name": emp.name,
                            "shift_id": shift.shift_id,
                            "shift_name": shift.name,
                            "day": k,
                            "start_time": shift.start_time,
                            "end_time": shift.end_time,
                            "duration_hours": self._get_shift_duration(shift),
                            "cost": emp.hourly_wage * self._get_shift_duration(shift)
                        })
        
        schedule_df = pd.DataFrame(schedule_data)
        
        # Calculate metrics
        total_cost = schedule_df["cost"].sum() if not schedule_df.empty else 0
        total_hours = schedule_df["duration_hours"].sum() if not schedule_df.empty else 0
        
        # Employee workload distribution
        workload = schedule_df.groupby("employee_id")["duration_hours"].sum().to_dict()
        
        # Coverage metrics
        shift_coverage = {}
        for j, shift in enumerate(shifts):
            for k in range(n_days):
                assigned = sum(1 for i in range(len(employees)) if self.solution[i, j, k] > 0.5)
                shift_coverage[f"{shift.shift_id}_day_{k}"] = {
                    "required": shift.min_employees,
                    "assigned": assigned,
                    "coverage_ratio": assigned / shift.min_employees if shift.min_employees > 0 else 0
                }
        
        return {
            "status": "SUCCESS",
            "objective_value": self.objective_value,
            "solve_time": self.solve_time,
            "total_cost": total_cost,
            "total_hours": total_hours,
            "schedule": schedule_df,
            "workload_distribution": workload,
            "shift_coverage": shift_coverage,
            "solution_matrix": self.solution.tolist()
        }


def run_optimization_example():
    """Run a simple optimization example."""
    from data.workforce import generate_synthetic_workforce_data, SchedulingConfig
    
    # Generate test data
    employees, shifts = generate_synthetic_workforce_data(n_employees=5, n_shifts=7)
    
    # Create configuration
    config = SchedulingConfig(
        objective_type="minimize_cost",
        fairness_weight=0.1,
        max_solve_time=60
    )
    
    # Run optimization
    optimizer = SchedulingOptimizer(config)
    results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon=7)
    
    if results["status"] == "SUCCESS":
        print("Optimization successful!")
        print(f"Total cost: ${results['total_cost']:.2f}")
        print(f"Total hours: {results['total_hours']:.1f}")
        print(f"Solve time: {results['solve_time']:.2f}s")
        print("\nSchedule:")
        print(results["schedule"].to_string(index=False))
    else:
        print(f"Optimization failed: {results.get('message', 'Unknown error')}")


if __name__ == "__main__":
    run_optimization_example()
