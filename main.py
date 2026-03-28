#!/usr/bin/env python3
"""
Staff Scheduling System - Main Entry Point

This script provides the main interface for the staff scheduling optimization system.
It can be used to run optimizations, generate reports, and evaluate solutions.

Usage:
    python main.py --config configs/config.yaml --data synthetic --solver cvxpy
    python main.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.workforce import (
    Employee,
    SchedulingConfig,
    Shift,
    generate_synthetic_workforce_data,
    load_workforce_data,
    save_workforce_data,
)
from src.eval.metrics import SchedulingEvaluator
from src.optimization.scheduler import SchedulingOptimizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file."""
    config = OmegaConf.load(config_path)
    return config


def generate_data(config: DictConfig) -> tuple[List[Employee], List[Shift]]:
    """Generate or load workforce data based on configuration."""
    data_config = config.data
    
    if hasattr(data_config, 'synthetic'):
        logger.info("Generating synthetic workforce data")
        employees, shifts = generate_synthetic_workforce_data(
            n_employees=data_config.synthetic.n_employees,
            n_shifts=data_config.synthetic.n_shifts,
            seed=data_config.synthetic.random_seed,
        )
        
        # Save generated data
        save_workforce_data(employees, shifts, "data/raw")
        return employees, shifts
    
    elif hasattr(data_config, 'real'):
        logger.info("Loading real workforce data")
        employees, shifts = load_workforce_data("data/raw")
        return employees, shifts
    
    else:
        raise ValueError("No valid data configuration found")


def create_scheduling_config(config: DictConfig) -> SchedulingConfig:
    """Create SchedulingConfig from loaded configuration."""
    opt_config = config.optimization
    constraints = config.constraints
    
    return SchedulingConfig(
        objective_type=opt_config.objective_type,
        fairness_weight=opt_config.fairness_weight,
        max_solve_time=opt_config.max_solve_time,
        max_consecutive_hours=constraints.max_consecutive_hours,
        min_rest_hours=constraints.min_rest_hours,
        max_shifts_per_week=constraints.max_shifts_per_week,
        service_level_target=constraints.service_level_target,
        overtime_cost_multiplier=constraints.overtime_cost_multiplier,
    )


def run_optimization(
    employees: List[Employee],
    shifts: List[Shift],
    config: SchedulingConfig,
    solver_type: str,
    planning_horizon: int = 7,
) -> Dict[str, Any]:
    """Run staff scheduling optimization."""
    logger.info(f"Starting optimization with {solver_type} solver")
    
    optimizer = SchedulingOptimizer(config)
    
    if solver_type.lower() == "cvxpy":
        results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon)
    elif solver_type.lower() == "pulp":
        results = optimizer.optimize_pulp(employees, shifts, planning_horizon)
    else:
        raise ValueError(f"Unknown solver type: {solver_type}")
    
    return results


def evaluate_solution(
    results: Dict[str, Any],
    employees: List[Employee],
    shifts: List[Shift],
    config: SchedulingConfig,
) -> Dict[str, Any]:
    """Evaluate optimization results."""
    logger.info("Evaluating optimization results")
    
    evaluator = SchedulingEvaluator()
    evaluation = evaluator.evaluate_solution(results, employees, shifts, config.model_dump())
    
    return evaluation


def save_results(
    results: Dict[str, Any],
    evaluation: Dict[str, Any],
    output_dir: str = "assets/results",
) -> None:
    """Save optimization results and evaluation."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save schedule
    if results["status"] == "SUCCESS" and not results["schedule"].empty:
        schedule_path = output_path / "schedule.csv"
        results["schedule"].to_csv(schedule_path, index=False)
        logger.info(f"Saved schedule to {schedule_path}")
    
    # Save evaluation report
    if evaluation["status"] == "SUCCESS":
        evaluator = SchedulingEvaluator()
        report = evaluator.generate_evaluation_report(evaluation)
        
        report_path = output_path / "evaluation_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        logger.info(f"Saved evaluation report to {report_path}")
        
        # Save metrics as JSON
        metrics_path = output_path / "metrics.json"
        import json
        with open(metrics_path, "w") as f:
            json.dump(evaluation, f, indent=2, default=str)
        logger.info(f"Saved metrics to {metrics_path}")


def print_summary(results: Dict[str, Any], evaluation: Dict[str, Any]) -> None:
    """Print optimization summary."""
    print("\n" + "="*60)
    print("STAFF SCHEDULING OPTIMIZATION SUMMARY")
    print("="*60)
    
    if results["status"] == "SUCCESS":
        print(f"✅ Optimization Status: SUCCESS")
        print(f"💰 Total Cost: ${results['total_cost']:.2f}")
        print(f"⏰ Total Hours: {results['total_hours']:.1f}")
        print(f"🕐 Solve Time: {results['solve_time']:.2f}s")
        
        if evaluation["status"] == "SUCCESS":
            print(f"📊 Overall Score: {evaluation['overall_score']:.3f}/1.000")
            print(f"🎯 Service Level: {evaluation['business_kpis']['service_level']:.1%}")
            print(f"⚖️ Fairness Score: {evaluation['fairness_metrics']['fairness_score']:.3f}")
            print(f"📈 Utilization Rate: {evaluation['business_kpis']['utilization_rate']:.1%}")
        
        print(f"\n📋 Schedule contains {len(results['schedule'])} assignments")
        
    else:
        print(f"❌ Optimization Status: {results['status']}")
        print(f"Error: {results.get('message', 'Unknown error')}")
    
    print("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Staff Scheduling Optimization System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --config configs/config.yaml --data synthetic --solver cvxpy
    python main.py --config configs/config.yaml --data real --solver pulp --horizon 14
    python main.py --help
        """,
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data",
        type=str,
        choices=["synthetic", "real"],
        default="synthetic",
        help="Data source type",
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=["cvxpy", "pulp"],
        default="cvxpy",
        help="Optimization solver to use",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="Planning horizon in days",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="assets/results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Load configuration
        logger.info(f"Loading configuration from {args.config}")
        config = load_config(args.config)
        
        # Override data type in config
        if args.data == "synthetic":
            config.data = {"synthetic": config.data.synthetic}
        else:
            config.data = {"real": config.data.real}
        
        # Generate or load data
        employees, shifts = generate_data(config)
        logger.info(f"Loaded {len(employees)} employees and {len(shifts)} shifts")
        
        # Create scheduling configuration
        scheduling_config = create_scheduling_config(config)
        
        # Run optimization
        results = run_optimization(
            employees, shifts, scheduling_config, args.solver, args.horizon
        )
        
        # Evaluate results
        if results["status"] == "SUCCESS":
            evaluation = evaluate_solution(results, employees, shifts, scheduling_config)
            
            # Save results
            save_results(results, evaluation, args.output)
            
            # Print summary
            print_summary(results, evaluation)
        else:
            print_summary(results, {"status": "FAILED"})
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
