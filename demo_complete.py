#!/usr/bin/env python3
"""
Staff Scheduling System - Complete Demo

This script demonstrates the complete staff scheduling optimization system
with all features including optimization, evaluation, and explainability.

DISCLAIMER: This is an experimental research/education tool. Do not use for
automated decision-making without human review and validation.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.workforce import generate_synthetic_workforce_data, SchedulingConfig
from optimization.scheduler import SchedulingOptimizer
from eval.metrics import SchedulingEvaluator


def main():
    """Run complete system demonstration."""
    print("=" * 60)
    print("STAFF SCHEDULING OPTIMIZATION SYSTEM - COMPLETE DEMO")
    print("=" * 60)
    print()
    
    # Generate synthetic workforce data
    print("📊 Generating synthetic workforce data...")
    employees, shifts = generate_synthetic_workforce_data(
        n_employees=5,
        n_shifts=8,
        seed=42
    )
    print(f"✅ Generated {len(employees)} employees and {len(shifts)} shifts")
    print()
    
    # Display workforce overview
    print("👥 WORKFORCE OVERVIEW:")
    print("-" * 30)
    for i, emp in enumerate(employees[:3]):  # Show first 3 employees
        print(f"Employee {i+1}: {emp.employee_id} - {emp.name}")
        print(f"  Skills: {', '.join(emp.skills)}")
        print(f"  Wage: ${emp.hourly_wage:.2f}/hour")
        print(f"  Max Hours: {emp.max_hours_per_week}")
        print()
    
    print("🕐 SHIFTS OVERVIEW:")
    print("-" * 30)
    for i, shift in enumerate(shifts[:3]):  # Show first 3 shifts
        duration = shift.end_time - shift.start_time if shift.end_time > shift.start_time else 24 - shift.start_time + shift.end_time
        print(f"Shift {i+1}: {shift.shift_id} - {shift.name}")
        print(f"  Time: {shift.start_time:02d}:00 - {shift.end_time:02d}:00 ({duration}h)")
        print(f"  Required Skills: {', '.join(shift.required_skills)}")
        print(f"  Staff Needed: {shift.min_employees}-{shift.max_employees}")
        print()
    
    # Create optimization configuration
    print("⚙️ CONFIGURATION:")
    print("-" * 30)
    config = SchedulingConfig(
        objective_type="minimize_cost",
        fairness_weight=0.1,
        max_solve_time=60,
        max_consecutive_hours=8,
        min_rest_hours=8,
        service_level_target=0.95
    )
    print(f"Objective: {config.objective_type}")
    print(f"Fairness Weight: {config.fairness_weight:.1%}")
    print(f"Max Solve Time: {config.max_solve_time}s")
    print(f"Service Level Target: {config.service_level_target:.1%}")
    print()
    
    # Run optimization
    print("🚀 RUNNING OPTIMIZATION...")
    print("-" * 30)
    optimizer = SchedulingOptimizer(config)
    results = optimizer.optimize_pulp(employees, shifts, planning_horizon=7)
    
    if results["status"] == "SUCCESS":
        print("✅ Optimization completed successfully!")
        print(f"💰 Total Cost: ${results['total_cost']:.2f}")
        print(f"⏰ Total Hours: {results['total_hours']:.1f}")
        print(f"🕐 Solve Time: {results['solve_time']:.2f}s")
        print(f"📋 Assignments: {len(results['schedule'])}")
        print()
        
        # Show sample schedule
        print("📅 SAMPLE SCHEDULE:")
        print("-" * 30)
        schedule_df = results["schedule"]
        if not schedule_df.empty:
            sample_schedule = schedule_df.head(5)
            for _, row in sample_schedule.iterrows():
                print(f"{row['employee_name']} -> {row['shift_name']} (Day {row['day']})")
                print(f"  Time: {row['start_time']:02d}:00-{row['end_time']:02d}:00")
                print(f"  Cost: ${row['cost']:.2f}")
                print()
        
        # Evaluate the solution
        print("📊 EVALUATING SOLUTION...")
        print("-" * 30)
        evaluator = SchedulingEvaluator()
        evaluation = evaluator.evaluate_solution(results, employees, shifts, config.model_dump())
        
        if evaluation["status"] == "SUCCESS":
            print("✅ Evaluation completed successfully!")
            print()
            
            # Display key metrics
            print("📈 KEY METRICS:")
            print("-" * 30)
            print(f"Overall Score: {evaluation['overall_score']:.3f}/1.000")
            print()
            
            # Business KPIs
            kpis = evaluation["business_kpis"]
            print("💼 BUSINESS KPIs:")
            print(f"  Service Level: {kpis['service_level']:.1%}")
            print(f"  Utilization Rate: {kpis['utilization_rate']:.1%}")
            print(f"  Fill Rate: {kpis['fill_rate']:.1%}")
            print(f"  Total Cost: ${kpis['total_cost']:.2f}")
            print(f"  Avg Cost/Hour: ${kpis['avg_cost_per_hour']:.2f}")
            print()
            
            # Fairness metrics
            fairness = evaluation["fairness_metrics"]
            print("⚖️ FAIRNESS METRICS:")
            print(f"  Workload Variance: {fairness['workload_variance']:.2f}")
            print(f"  Gini Coefficient: {fairness['gini_coefficient']:.3f}")
            print(f"  Max/Min Ratio: {fairness['max_min_ratio']:.2f}")
            print(f"  Coefficient of Variation: {fairness['coefficient_of_variation']:.3f}")
            print()
            
            # Coverage metrics
            coverage = evaluation["coverage_metrics"]
            print("🎯 COVERAGE METRICS:")
            print(f"  Avg Coverage Ratio: {coverage['avg_coverage_ratio']:.2f}")
            print(f"  Understaffed Shifts: {coverage['understaffed_shifts']}")
            print(f"  Overstaffed Shifts: {coverage['overstaffed_shifts']}")
            print()
            
            # Constraint compliance
            constraints = evaluation["constraint_metrics"]
            print("📋 CONSTRAINT COMPLIANCE:")
            print(f"  Compliance Rate: {constraints['compliance_rate']:.1%}")
            print(f"  Violations: {constraints['constraint_violations']}")
            print()
            
            # Generate comprehensive report
            print("📄 COMPREHENSIVE EVALUATION REPORT:")
            print("=" * 60)
            report = evaluator.generate_evaluation_report(evaluation)
            print(report)
            
        else:
            print(f"❌ Evaluation failed: {evaluation.get('message', 'Unknown error')}")
    
    else:
        print(f"❌ Optimization failed: {results.get('message', 'Unknown error')}")
    
    print()
    print("=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print()
    print("🔗 NEXT STEPS:")
    print("- Run 'streamlit run demo/app.py' for interactive demo")
    print("- Use 'python main.py --help' for command-line options")
    print("- Review DISCLAIMER.md for important usage guidelines")
    print()
    print("⚠️  REMEMBER: This is a research/education tool.")
    print("   Always validate results and ensure compliance with")
    print("   local labor laws before implementing in production.")


if __name__ == "__main__":
    main()
