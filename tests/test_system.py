"""
Test suite for the Staff Scheduling System.

This module contains comprehensive tests for all components of the system.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.workforce import Employee, Shift, SchedulingConfig, generate_synthetic_workforce_data
from optimization.scheduler import SchedulingOptimizer
from eval.metrics import SchedulingEvaluator


class TestWorkforceData:
    """Test workforce data models and generation."""
    
    def test_employee_model(self):
        """Test Employee model validation."""
        employee = Employee(
            employee_id="EMP_001",
            name="Test Employee",
            skills=["cashier", "manager"],
            hourly_wage=15.50,
            max_hours_per_week=40,
            min_hours_per_week=20
        )
        
        assert employee.employee_id == "EMP_001"
        assert employee.hourly_wage == 15.50
        assert len(employee.skills) == 2
    
    def test_shift_model(self):
        """Test Shift model validation."""
        shift = Shift(
            shift_id="SHIFT_001",
            name="Morning Shift",
            start_time=6,
            end_time=14,
            required_skills=["cashier"],
            min_employees=1,
            max_employees=3
        )
        
        assert shift.shift_id == "SHIFT_001"
        assert shift.start_time == 6
        assert shift.end_time == 14
    
    def test_scheduling_config(self):
        """Test SchedulingConfig model validation."""
        config = SchedulingConfig(
            objective_type="minimize_cost",
            fairness_weight=0.1,
            max_solve_time=300
        )
        
        assert config.objective_type == "minimize_cost"
        assert config.fairness_weight == 0.1
        assert config.max_solve_time == 300
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        employees, shifts = generate_synthetic_workforce_data(n_employees=5, n_shifts=7)
        
        assert len(employees) == 5
        assert len(shifts) == 7
        
        # Check employee properties
        for emp in employees:
            assert isinstance(emp, Employee)
            assert emp.hourly_wage > 0
            assert emp.max_hours_per_week > 0
        
        # Check shift properties
        for shift in shifts:
            assert isinstance(shift, Shift)
            assert 0 <= shift.start_time <= 23
            assert 0 <= shift.end_time <= 23


class TestSchedulingOptimizer:
    """Test scheduling optimization functionality."""
    
    def setup_method(self):
        """Set up test data."""
        self.employees, self.shifts = generate_synthetic_workforce_data(n_employees=3, n_shifts=4)
        self.config = SchedulingConfig(
            objective_type="minimize_cost",
            fairness_weight=0.1,
            max_solve_time=60
        )
        self.optimizer = SchedulingOptimizer(self.config)
    
    def test_optimizer_initialization(self):
        """Test optimizer initialization."""
        assert self.optimizer.config == self.config
        assert self.optimizer.solution is None
        assert self.optimizer.objective_value is None
    
    def test_shift_duration_calculation(self):
        """Test shift duration calculation."""
        # Regular shift
        shift1 = Shift(shift_id="S1", name="Morning", start_time=6, end_time=14)
        duration1 = self.optimizer._get_shift_duration(shift1)
        assert duration1 == 8
        
        # Overnight shift
        shift2 = Shift(shift_id="S2", name="Night", start_time=22, end_time=6)
        duration2 = self.optimizer._get_shift_duration(shift2)
        assert duration2 == 8
    
    def test_employee_availability_check(self):
        """Test employee availability checking."""
        employee = Employee(
            employee_id="EMP_001",
            name="Test",
            hourly_wage=15.0,
            availability={"0": [6, 7, 8, 9, 10, 11, 12, 13, 14]}
        )
        
        shift = Shift(shift_id="S1", name="Morning", start_time=6, end_time=14)
        
        # Should be available
        assert self.optimizer._is_employee_available(employee, shift, 0)
        
        # Should not be available (different day)
        assert not self.optimizer._is_employee_available(employee, shift, 1)
    
    def test_skill_requirement_check(self):
        """Test skill requirement checking."""
        employee = Employee(
            employee_id="EMP_001",
            name="Test",
            hourly_wage=15.0,
            skills=["cashier", "manager"]
        )
        
        shift1 = Shift(shift_id="S1", name="Morning", start_time=6, end_time=14, required_skills=["cashier"])
        shift2 = Shift(shift_id="S2", name="Evening", start_time=18, end_time=2, required_skills=["security"])
        
        # Should have required skills
        assert self.optimizer._has_required_skills(employee, shift1)
        
        # Should not have required skills
        assert not self.optimizer._has_required_skills(employee, shift2)


class TestSchedulingEvaluator:
    """Test evaluation and metrics functionality."""
    
    def setup_method(self):
        """Set up test data."""
        self.evaluator = SchedulingEvaluator()
        
        # Create mock results
        self.mock_schedule = pd.DataFrame([
            {
                "employee_id": "EMP_001",
                "employee_name": "Employee 1",
                "shift_id": "SHIFT_001",
                "shift_name": "Morning",
                "day": 0,
                "start_time": 6,
                "end_time": 14,
                "duration_hours": 8,
                "cost": 120.0
            },
            {
                "employee_id": "EMP_002",
                "employee_name": "Employee 2",
                "shift_id": "SHIFT_002",
                "shift_name": "Afternoon",
                "day": 0,
                "start_time": 14,
                "end_time": 22,
                "duration_hours": 8,
                "cost": 100.0
            }
        ])
        
        self.mock_results = {
            "status": "SUCCESS",
            "schedule": self.mock_schedule,
            "total_cost": 220.0,
            "total_hours": 16.0,
            "solve_time": 1.5,
            "objective_value": 220.0
        }
        
        self.mock_employees = [
            Employee(employee_id="EMP_001", name="Employee 1", hourly_wage=15.0, max_hours_per_week=40),
            Employee(employee_id="EMP_002", name="Employee 2", hourly_wage=12.5, max_hours_per_week=40)
        ]
        
        self.mock_shifts = [
            Shift(shift_id="SHIFT_001", name="Morning", start_time=6, end_time=14, min_employees=1),
            Shift(shift_id="SHIFT_002", name="Afternoon", start_time=14, end_time=22, min_employees=1)
        ]
        
        self.mock_config = {"service_level_target": 0.95}
    
    def test_business_kpis_calculation(self):
        """Test business KPIs calculation."""
        kpis = self.evaluator._calculate_business_kpis(
            self.mock_schedule, self.mock_employees, self.mock_shifts, self.mock_config
        )
        
        assert "service_level" in kpis
        assert "utilization_rate" in kpis
        assert "total_cost" in kpis
        assert "total_hours" in kpis
        assert kpis["total_cost"] == 220.0
        assert kpis["total_hours"] == 16.0
    
    def test_fairness_metrics_calculation(self):
        """Test fairness metrics calculation."""
        fairness = self.evaluator._calculate_fairness_metrics(self.mock_schedule, self.mock_employees)
        
        assert "workload_variance" in fairness
        assert "gini_coefficient" in fairness
        assert "fairness_score" in fairness
        assert 0 <= fairness["gini_coefficient"] <= 1
        assert 0 <= fairness["fairness_score"] <= 1
    
    def test_gini_coefficient_calculation(self):
        """Test Gini coefficient calculation."""
        # Perfect equality
        values_equal = [10, 10, 10, 10]
        gini_equal = self.evaluator._calculate_gini_coefficient(values_equal)
        assert gini_equal == 0.0
        
        # Perfect inequality
        values_unequal = [0, 0, 0, 40]
        gini_unequal = self.evaluator._calculate_gini_coefficient(values_unequal)
        assert gini_unequal == 1.0
    
    def test_evaluation_complete(self):
        """Test complete evaluation process."""
        evaluation = self.evaluator.evaluate_solution(
            self.mock_results, self.mock_employees, self.mock_shifts, self.mock_config
        )
        
        assert evaluation["status"] == "SUCCESS"
        assert "business_kpis" in evaluation
        assert "fairness_metrics" in evaluation
        assert "optimization_metrics" in evaluation
        assert "overall_score" in evaluation
        assert 0 <= evaluation["overall_score"] <= 1
    
    def test_leaderboard_creation(self):
        """Test leaderboard creation."""
        evaluations = [
            {
                "status": "SUCCESS",
                "overall_score": 0.8,
                "business_kpis": {"service_level": 0.9, "total_cost": 200},
                "fairness_metrics": {"fairness_score": 0.7},
                "optimization_metrics": {"solve_time": 1.0},
                "constraint_metrics": {"compliance_rate": 0.95}
            },
            {
                "status": "SUCCESS",
                "overall_score": 0.6,
                "business_kpis": {"service_level": 0.8, "total_cost": 250},
                "fairness_metrics": {"fairness_score": 0.5},
                "optimization_metrics": {"solve_time": 2.0},
                "constraint_metrics": {"compliance_rate": 0.85}
            }
        ]
        
        leaderboard = self.evaluator.create_leaderboard(evaluations)
        
        assert len(leaderboard) == 2
        assert leaderboard.iloc[0]["overall_score"] == 0.8  # Should be sorted by score
        assert leaderboard.iloc[0]["rank"] == 1


class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_optimization(self):
        """Test complete optimization workflow."""
        # Generate data
        employees, shifts = generate_synthetic_workforce_data(n_employees=3, n_shifts=4)
        
        # Create configuration
        config = SchedulingConfig(
            objective_type="minimize_cost",
            fairness_weight=0.1,
            max_solve_time=60
        )
        
        # Run optimization
        optimizer = SchedulingOptimizer(config)
        results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon=3)
        
        # Evaluate results
        if results["status"] == "SUCCESS":
            evaluator = SchedulingEvaluator()
            evaluation = evaluator.evaluate_solution(results, employees, shifts, config.model_dump())
            
            assert evaluation["status"] == "SUCCESS"
            assert "overall_score" in evaluation
            assert 0 <= evaluation["overall_score"] <= 1


if __name__ == "__main__":
    pytest.main([__file__])
