"""
Explainability and Decision Logging for Staff Scheduling

This module provides explainability features including SHAP analysis,
decision logs, and constraint violation explanations.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class SchedulingExplainer:
    """
    Explainability engine for staff scheduling decisions.
    
    Provides SHAP analysis, decision logs, and constraint explanations.
    """
    
    def __init__(self):
        """Initialize the explainer."""
        self.decision_logs = []
        self.constraint_violations = []
        self.feature_importance = None
        
    def log_decision(
        self,
        employee_id: str,
        shift_id: str,
        day: int,
        assigned: bool,
        reason: str,
        constraints_checked: List[str],
        scores: Dict[str, float]
    ) -> None:
        """
        Log a scheduling decision with explanation.
        
        Args:
            employee_id: ID of the employee
            shift_id: ID of the shift
            day: Day of the week
            assigned: Whether employee was assigned
            reason: Explanation for the decision
            constraints_checked: List of constraints that were checked
            scores: Various scoring metrics
        """
        log_entry = {
            "timestamp": pd.Timestamp.now(),
            "employee_id": employee_id,
            "shift_id": shift_id,
            "day": day,
            "assigned": assigned,
            "reason": reason,
            "constraints_checked": constraints_checked,
            "scores": scores
        }
        
        self.decision_logs.append(log_entry)
        logger.debug(f"Logged decision: {employee_id} -> {shift_id} on day {day}: {assigned}")
    
    def log_constraint_violation(
        self,
        constraint_type: str,
        employee_id: str,
        shift_id: str,
        day: int,
        violation_details: str,
        severity: str = "warning"
    ) -> None:
        """
        Log a constraint violation.
        
        Args:
            constraint_type: Type of constraint violated
            employee_id: ID of the employee
            shift_id: ID of the shift
            day: Day of the week
            violation_details: Details of the violation
            severity: Severity level (info, warning, error)
        """
        violation_entry = {
            "timestamp": pd.Timestamp.now(),
            "constraint_type": constraint_type,
            "employee_id": employee_id,
            "shift_id": shift_id,
            "day": day,
            "violation_details": violation_details,
            "severity": severity
        }
        
        self.constraint_violations.append(violation_entry)
        logger.warning(f"Constraint violation: {constraint_type} - {violation_details}")
    
    def analyze_feature_importance(
        self,
        schedule_df: pd.DataFrame,
        employees: List[Any],
        shifts: List[Any]
    ) -> Dict[str, float]:
        """
        Analyze feature importance using SHAP values.
        
        Args:
            schedule_df: Schedule dataframe
            employees: List of employees
            shifts: List of shifts
            
        Returns:
            Dictionary of feature importance scores
        """
        if schedule_df.empty:
            return {}
        
        # Prepare features for SHAP analysis
        features_df = self._prepare_features_for_shap(schedule_df, employees, shifts)
        
        # Create target variable (assignment decision)
        target = np.ones(len(features_df))  # All rows represent assignments
        
        # Train a simple model for SHAP analysis
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(features_df, target)
        
        # Calculate SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features_df)
        
        # Calculate feature importance
        feature_importance = {}
        for i, feature in enumerate(features_df.columns):
            feature_importance[feature] = np.mean(np.abs(shap_values[:, i]))
        
        self.feature_importance = feature_importance
        return feature_importance
    
    def _prepare_features_for_shap(
        self,
        schedule_df: pd.DataFrame,
        employees: List[Any],
        shifts: List[Any]
    ) -> pd.DataFrame:
        """Prepare features for SHAP analysis."""
        
        # Create employee lookup
        emp_lookup = {emp.employee_id: emp for emp in employees}
        shift_lookup = {shift.shift_id: shift for shift in shifts}
        
        features = []
        
        for _, row in schedule_df.iterrows():
            emp = emp_lookup[row["employee_id"]]
            shift = shift_lookup[row["shift_id"]]
            
            feature_row = {
                "employee_wage": emp.hourly_wage,
                "employee_max_hours": emp.max_hours_per_week,
                "employee_min_hours": emp.min_hours_per_week,
                "shift_duration": shift.end_time - shift.start_time if shift.end_time > shift.start_time else 24 - shift.start_time + shift.end_time,
                "shift_priority": shift.priority,
                "shift_min_employees": shift.min_employees,
                "shift_max_employees": shift.max_employees,
                "day_of_week": row["day"],
                "start_time": row["start_time"],
                "end_time": row["end_time"],
                "cost": row["cost"],
                "duration_hours": row["duration_hours"]
            }
            
            # Add skill match features
            skill_match = len(set(emp.skills) & set(shift.required_skills))
            feature_row["skill_match_count"] = skill_match
            feature_row["skill_match_ratio"] = skill_match / len(shift.required_skills) if shift.required_skills else 0
            
            features.append(feature_row)
        
        return pd.DataFrame(features)
    
    def generate_explanation_report(
        self,
        schedule_df: pd.DataFrame,
        employees: List[Any],
        shifts: List[Any]
    ) -> str:
        """
        Generate a comprehensive explanation report.
        
        Args:
            schedule_df: Schedule dataframe
            employees: List of employees
            shifts: List of shifts
            
        Returns:
            Formatted explanation report
        """
        report = []
        report.append("=== SCHEDULING DECISION EXPLANATION REPORT ===\n")
        
        # Decision summary
        report.append("DECISION SUMMARY:")
        total_decisions = len(self.decision_logs)
        assigned_decisions = sum(1 for log in self.decision_logs if log["assigned"])
        report.append(f"  Total Decisions: {total_decisions}")
        report.append(f"  Assignments Made: {assigned_decisions}")
        report.append(f"  Assignment Rate: {assigned_decisions/total_decisions:.1%}" if total_decisions > 0 else "  Assignment Rate: 0%")
        report.append("")
        
        # Constraint violations
        if self.constraint_violations:
            report.append("CONSTRAINT VIOLATIONS:")
            violation_counts = {}
            for violation in self.constraint_violations:
                constraint_type = violation["constraint_type"]
                violation_counts[constraint_type] = violation_counts.get(constraint_type, 0) + 1
            
            for constraint_type, count in violation_counts.items():
                report.append(f"  {constraint_type}: {count} violations")
            report.append("")
        
        # Feature importance
        if self.feature_importance:
            report.append("FEATURE IMPORTANCE (SHAP Analysis):")
            sorted_features = sorted(
                self.feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            for feature, importance in sorted_features[:10]:  # Top 10 features
                report.append(f"  {feature}: {importance:.3f}")
            report.append("")
        
        # Decision patterns
        report.append("DECISION PATTERNS:")
        
        # Most common reasons for assignment
        assignment_reasons = {}
        for log in self.decision_logs:
            if log["assigned"]:
                reason = log["reason"]
                assignment_reasons[reason] = assignment_reasons.get(reason, 0) + 1
        
        if assignment_reasons:
            report.append("  Most Common Assignment Reasons:")
            sorted_reasons = sorted(assignment_reasons.items(), key=lambda x: x[1], reverse=True)
            for reason, count in sorted_reasons[:5]:
                report.append(f"    {reason}: {count} times")
        
        # Employee workload analysis
        if not schedule_df.empty:
            workload_by_employee = schedule_df.groupby("employee_id")["duration_hours"].sum()
            report.append("  Employee Workload Distribution:")
            for emp_id, hours in workload_by_employee.items():
                emp_name = next((emp.name for emp in employees if emp.employee_id == emp_id), emp_id)
                report.append(f"    {emp_name}: {hours:.1f} hours")
        
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS:")
        if self.constraint_violations:
            report.append("  - Review constraint settings to reduce violations")
        if self.feature_importance:
            top_feature = max(self.feature_importance.items(), key=lambda x: x[1])
            report.append(f"  - Focus on {top_feature[0]} as it has highest impact")
        report.append("  - Monitor fairness metrics regularly")
        report.append("  - Validate decisions with domain experts")
        
        return "\n".join(report)
    
    def get_decision_logs(self) -> pd.DataFrame:
        """Get decision logs as a DataFrame."""
        if not self.decision_logs:
            return pd.DataFrame()
        
        return pd.DataFrame(self.decision_logs)
    
    def get_constraint_violations(self) -> pd.DataFrame:
        """Get constraint violations as a DataFrame."""
        if not self.constraint_violations:
            return pd.DataFrame()
        
        return pd.DataFrame(self.constraint_violations)
    
    def clear_logs(self) -> None:
        """Clear all logs and violations."""
        self.decision_logs.clear()
        self.constraint_violations.clear()
        self.feature_importance = None
        logger.info("Cleared all decision logs and constraint violations")


def run_explainability_example():
    """Run a simple explainability example."""
    from ..data.workforce import generate_synthetic_workforce_data, SchedulingConfig
    from ..optimization.scheduler import SchedulingOptimizer
    
    # Generate test data
    employees, shifts = generate_synthetic_workforce_data(n_employees=5, n_shifts=7)
    
    # Create configuration
    config = SchedulingConfig()
    
    # Run optimization
    optimizer = SchedulingOptimizer(config)
    results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon=7)
    
    if results["status"] == "SUCCESS":
        # Create explainer and analyze
        explainer = SchedulingExplainer()
        
        # Log some example decisions
        schedule_df = results["schedule"]
        for _, row in schedule_df.iterrows():
            explainer.log_decision(
                employee_id=row["employee_id"],
                shift_id=row["shift_id"],
                day=row["day"],
                assigned=True,
                reason="Optimal assignment based on cost and constraints",
                constraints_checked=["availability", "skills", "hours"],
                scores={"cost": row["cost"], "priority": 1.0}
            )
        
        # Analyze feature importance
        feature_importance = explainer.analyze_feature_importance(schedule_df, employees, shifts)
        
        # Generate report
        report = explainer.generate_explanation_report(schedule_df, employees, shifts)
        print(report)
    else:
        print(f"Optimization failed: {results.get('message', 'Unknown error')}")


if __name__ == "__main__":
    run_explainability_example()
