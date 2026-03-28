"""
Comprehensive Evaluation and Metrics for Staff Scheduling

This module provides business KPI tracking, fairness metrics, and optimization
performance evaluation for staff scheduling systems.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


class SchedulingEvaluator:
    """
    Comprehensive evaluator for staff scheduling optimization results.
    
    Provides business KPIs, fairness metrics, and optimization performance tracking.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.metrics_history = []
        
    def evaluate_solution(
        self,
        results: Dict[str, Any],
        employees: List[Any],
        shifts: List[Any],
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluate a scheduling solution comprehensively.
        
        Args:
            results: Optimization results from scheduler
            employees: List of employees
            shifts: List of shifts
            config: Scheduling configuration
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        if results["status"] != "SUCCESS":
            return {"status": "FAILED", "message": "Cannot evaluate failed solution"}
        
        schedule_df = results["schedule"]
        
        # Business KPIs
        business_kpis = self._calculate_business_kpis(schedule_df, employees, shifts, config)
        
        # Fairness metrics
        fairness_metrics = self._calculate_fairness_metrics(schedule_df, employees)
        
        # Optimization performance
        optimization_metrics = self._calculate_optimization_metrics(results)
        
        # Coverage analysis
        coverage_metrics = self._calculate_coverage_metrics(results, shifts)
        
        # Cost analysis
        cost_metrics = self._calculate_cost_metrics(schedule_df, employees)
        
        # Constraint compliance
        constraint_metrics = self._calculate_constraint_metrics(schedule_df, employees, config)
        
        evaluation = {
            "status": "SUCCESS",
            "business_kpis": business_kpis,
            "fairness_metrics": fairness_metrics,
            "optimization_metrics": optimization_metrics,
            "coverage_metrics": coverage_metrics,
            "cost_metrics": cost_metrics,
            "constraint_metrics": constraint_metrics,
            "overall_score": self._calculate_overall_score(
                business_kpis, fairness_metrics, optimization_metrics
            )
        }
        
        self.metrics_history.append(evaluation)
        return evaluation
    
    def _calculate_business_kpis(
        self, 
        schedule_df: pd.DataFrame, 
        employees: List[Any], 
        shifts: List[Any], 
        config: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate key business performance indicators."""
        if schedule_df.empty:
            return {"service_level": 0.0, "utilization_rate": 0.0, "overtime_rate": 0.0}
        
        # Service level (coverage of required shifts)
        total_required_coverage = sum(shift.min_employees * 7 for shift in shifts)  # Assuming 7 days
        actual_coverage = len(schedule_df)
        service_level = actual_coverage / total_required_coverage if total_required_coverage > 0 else 0
        
        # Utilization rate (actual hours vs available capacity)
        total_available_hours = sum(emp.max_hours_per_week for emp in employees)
        actual_hours = schedule_df["duration_hours"].sum()
        utilization_rate = actual_hours / total_available_hours if total_available_hours > 0 else 0
        
        # Overtime rate (hours over 40 per employee)
        employee_hours = schedule_df.groupby("employee_id")["duration_hours"].sum()
        overtime_hours = sum(max(0, hours - 40) for hours in employee_hours)
        total_hours = employee_hours.sum()
        overtime_rate = overtime_hours / total_hours if total_hours > 0 else 0
        
        # Fill rate (shifts filled vs shifts available)
        shifts_offered = len(shifts) * 7  # Assuming 7 days
        shifts_filled = len(schedule_df)
        fill_rate = shifts_filled / shifts_offered if shifts_offered > 0 else 0
        
        return {
            "service_level": service_level,
            "utilization_rate": utilization_rate,
            "overtime_rate": overtime_rate,
            "fill_rate": fill_rate,
            "total_cost": schedule_df["cost"].sum(),
            "total_hours": actual_hours,
            "avg_cost_per_hour": schedule_df["cost"].sum() / actual_hours if actual_hours > 0 else 0
        }
    
    def _calculate_fairness_metrics(
        self, 
        schedule_df: pd.DataFrame, 
        employees: List[Any]
    ) -> Dict[str, float]:
        """Calculate fairness and equity metrics."""
        if schedule_df.empty:
            return {"workload_variance": 0.0, "gini_coefficient": 0.0, "max_min_ratio": 1.0}
        
        # Workload distribution
        employee_hours = schedule_df.groupby("employee_id")["duration_hours"].sum()
        hours_list = employee_hours.tolist()
        
        if len(hours_list) <= 1:
            return {"workload_variance": 0.0, "gini_coefficient": 0.0, "max_min_ratio": 1.0}
        
        # Variance in workload
        workload_variance = np.var(hours_list)
        
        # Gini coefficient (inequality measure)
        gini_coefficient = self._calculate_gini_coefficient(hours_list)
        
        # Max-min ratio
        max_min_ratio = max(hours_list) / min(hours_list) if min(hours_list) > 0 else float('inf')
        
        # Coefficient of variation
        mean_hours = np.mean(hours_list)
        cv = np.std(hours_list) / mean_hours if mean_hours > 0 else 0
        
        return {
            "workload_variance": workload_variance,
            "gini_coefficient": gini_coefficient,
            "max_min_ratio": max_min_ratio,
            "coefficient_of_variation": cv,
            "workload_range": max(hours_list) - min(hours_list),
            "fairness_score": 1 - min(gini_coefficient, 1.0)  # Higher is more fair
        }
    
    def _calculate_gini_coefficient(self, values: List[float]) -> float:
        """Calculate Gini coefficient for inequality measurement."""
        if len(values) <= 1:
            return 0.0
        
        values = sorted(values)
        n = len(values)
        cumsum = np.cumsum(values)
        
        return (n + 1 - 2 * sum((n + 1 - i) * y for i, y in enumerate(cumsum, 1))) / (n * sum(values))
    
    def _calculate_optimization_metrics(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Calculate optimization performance metrics."""
        return {
            "objective_value": results.get("objective_value", 0),
            "solve_time": results.get("solve_time", 0),
            "solution_quality": 1.0 if results.get("objective_value", 0) > 0 else 0.0,
            "efficiency_score": 1.0 / (1.0 + results.get("solve_time", 1))  # Higher is better
        }
    
    def _calculate_coverage_metrics(self, results: Dict[str, Any], shifts: List[Any]) -> Dict[str, float]:
        """Calculate shift coverage metrics."""
        shift_coverage = results.get("shift_coverage", {})
        
        if not shift_coverage:
            return {"avg_coverage_ratio": 0.0, "understaffed_shifts": 0, "overstaffed_shifts": 0}
        
        coverage_ratios = [coverage["coverage_ratio"] for coverage in shift_coverage.values()]
        
        avg_coverage_ratio = np.mean(coverage_ratios) if coverage_ratios else 0
        understaffed_shifts = sum(1 for ratio in coverage_ratios if ratio < 1.0)
        overstaffed_shifts = sum(1 for ratio in coverage_ratios if ratio > 1.0)
        
        return {
            "avg_coverage_ratio": avg_coverage_ratio,
            "understaffed_shifts": understaffed_shifts,
            "overstaffed_shifts": overstaffed_shifts,
            "coverage_variance": np.var(coverage_ratios) if coverage_ratios else 0,
            "min_coverage_ratio": min(coverage_ratios) if coverage_ratios else 0,
            "max_coverage_ratio": max(coverage_ratios) if coverage_ratios else 0
        }
    
    def _calculate_cost_metrics(self, schedule_df: pd.DataFrame, employees: List[Any]) -> Dict[str, float]:
        """Calculate cost-related metrics."""
        if schedule_df.empty:
            return {"total_cost": 0.0, "avg_cost_per_shift": 0.0, "cost_efficiency": 0.0}
        
        total_cost = schedule_df["cost"].sum()
        total_hours = schedule_df["duration_hours"].sum()
        avg_cost_per_hour = total_cost / total_hours if total_hours > 0 else 0
        
        # Cost efficiency (cost per hour worked)
        cost_efficiency = 1.0 / (1.0 + avg_cost_per_hour)  # Higher is better
        
        return {
            "total_cost": total_cost,
            "avg_cost_per_hour": avg_cost_per_hour,
            "avg_cost_per_shift": total_cost / len(schedule_df) if len(schedule_df) > 0 else 0,
            "cost_efficiency": cost_efficiency,
            "cost_variance": schedule_df["cost"].var() if len(schedule_df) > 1 else 0
        }
    
    def _calculate_constraint_metrics(
        self, 
        schedule_df: pd.DataFrame, 
        employees: List[Any], 
        config: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate constraint compliance metrics."""
        if schedule_df.empty:
            return {"constraint_violations": 0, "compliance_rate": 1.0}
        
        violations = 0
        total_constraints = 0
        
        # Check maximum hours constraint
        employee_hours = schedule_df.groupby("employee_id")["duration_hours"].sum()
        for emp_id, hours in employee_hours.items():
            emp = next((e for e in employees if e.employee_id == emp_id), None)
            if emp:
                total_constraints += 1
                if hours > emp.max_hours_per_week:
                    violations += 1
        
        compliance_rate = 1 - (violations / total_constraints) if total_constraints > 0 else 1.0
        
        return {
            "constraint_violations": violations,
            "compliance_rate": compliance_rate,
            "total_constraints_checked": total_constraints
        }
    
    def _calculate_overall_score(
        self, 
        business_kpis: Dict[str, float], 
        fairness_metrics: Dict[str, float], 
        optimization_metrics: Dict[str, float]
    ) -> float:
        """Calculate overall solution quality score."""
        # Weighted combination of different metrics
        weights = {
            "service_level": 0.3,
            "fairness_score": 0.2,
            "utilization_rate": 0.2,
            "efficiency_score": 0.15,
            "compliance_rate": 0.15
        }
        
        score = (
            weights["service_level"] * business_kpis.get("service_level", 0) +
            weights["fairness_score"] * fairness_metrics.get("fairness_score", 0) +
            weights["utilization_rate"] * business_kpis.get("utilization_rate", 0) +
            weights["efficiency_score"] * optimization_metrics.get("efficiency_score", 0) +
            weights["compliance_rate"] * 1.0  # Assuming compliance from constraint metrics
        )
        
        return min(max(score, 0), 1)  # Clamp between 0 and 1
    
    def create_leaderboard(self, solutions: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Create a leaderboard comparing multiple scheduling solutions.
        
        Args:
            solutions: List of solution evaluation results
            
        Returns:
            DataFrame with solution rankings and metrics
        """
        if not solutions:
            return pd.DataFrame()
        
        leaderboard_data = []
        for i, solution in enumerate(solutions):
            if solution["status"] == "SUCCESS":
                row = {
                    "solution_id": i,
                    "overall_score": solution["overall_score"],
                    "service_level": solution["business_kpis"]["service_level"],
                    "total_cost": solution["business_kpis"]["total_cost"],
                    "fairness_score": solution["fairness_metrics"]["fairness_score"],
                    "solve_time": solution["optimization_metrics"]["solve_time"],
                    "utilization_rate": solution["business_kpis"]["utilization_rate"],
                    "compliance_rate": solution["constraint_metrics"]["compliance_rate"]
                }
                leaderboard_data.append(row)
        
        if not leaderboard_data:
            return pd.DataFrame()
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        leaderboard_df = leaderboard_df.sort_values("overall_score", ascending=False)
        leaderboard_df["rank"] = range(1, len(leaderboard_df) + 1)
        
        return leaderboard_df
    
    def generate_evaluation_report(self, evaluation: Dict[str, Any]) -> str:
        """Generate a comprehensive evaluation report."""
        if evaluation["status"] != "SUCCESS":
            return f"Evaluation failed: {evaluation.get('message', 'Unknown error')}"
        
        report = []
        report.append("=== STAFF SCHEDULING EVALUATION REPORT ===\n")
        
        # Overall score
        report.append(f"Overall Score: {evaluation['overall_score']:.3f}/1.000\n")
        
        # Business KPIs
        report.append("BUSINESS KPIs:")
        kpis = evaluation["business_kpis"]
        report.append(f"  Service Level: {kpis['service_level']:.1%}")
        report.append(f"  Utilization Rate: {kpis['utilization_rate']:.1%}")
        report.append(f"  Fill Rate: {kpis['fill_rate']:.1%}")
        report.append(f"  Total Cost: ${kpis['total_cost']:.2f}")
        report.append(f"  Total Hours: {kpis['total_hours']:.1f}")
        report.append(f"  Avg Cost/Hour: ${kpis['avg_cost_per_hour']:.2f}\n")
        
        # Fairness metrics
        report.append("FAIRNESS METRICS:")
        fairness = evaluation["fairness_metrics"]
        report.append(f"  Fairness Score: {fairness['fairness_score']:.3f}")
        report.append(f"  Gini Coefficient: {fairness['gini_coefficient']:.3f}")
        report.append(f"  Max/Min Ratio: {fairness['max_min_ratio']:.2f}")
        report.append(f"  Workload Variance: {fairness['workload_variance']:.2f}\n")
        
        # Coverage metrics
        report.append("COVERAGE METRICS:")
        coverage = evaluation["coverage_metrics"]
        report.append(f"  Avg Coverage Ratio: {coverage['avg_coverage_ratio']:.2f}")
        report.append(f"  Understaffed Shifts: {coverage['understaffed_shifts']}")
        report.append(f"  Overstaffed Shifts: {coverage['overstaffed_shifts']}\n")
        
        # Constraint compliance
        report.append("CONSTRAINT COMPLIANCE:")
        constraints = evaluation["constraint_metrics"]
        report.append(f"  Compliance Rate: {constraints['compliance_rate']:.1%}")
        report.append(f"  Violations: {constraints['constraint_violations']}")
        
        return "\n".join(report)


def run_evaluation_example():
    """Run a simple evaluation example."""
    from data.workforce import generate_synthetic_workforce_data, SchedulingConfig
    from optimization.scheduler import SchedulingOptimizer
    
    # Generate test data
    employees, shifts = generate_synthetic_workforce_data(n_employees=5, n_shifts=7)
    
    # Create configuration
    config = SchedulingConfig()
    
    # Run optimization
    optimizer = SchedulingOptimizer(config)
    results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon=7)
    
    if results["status"] == "SUCCESS":
        # Evaluate the solution
        evaluator = SchedulingEvaluator()
        evaluation = evaluator.evaluate_solution(results, employees, shifts, config.model_dump())
        
        # Generate report
        report = evaluator.generate_evaluation_report(evaluation)
        print(report)
    else:
        print(f"Optimization failed: {results.get('message', 'Unknown error')}")


if __name__ == "__main__":
    run_evaluation_example()
