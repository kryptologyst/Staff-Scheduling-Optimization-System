# Staff Scheduling Optimization System

A comprehensive staff scheduling optimization system with fairness constraints, advanced modeling capabilities, and business KPI tracking.

## ⚠️ DISCLAIMER

**This is an experimental research/education tool. Do not use for automated decision-making without human review and validation.**

This system is designed for:
- Research and educational purposes
- Demonstrating optimization techniques
- Exploring fairness in workforce scheduling
- Understanding business operations analytics

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Staff-Scheduling-Optimization-System.git
cd Staff-Scheduling-Optimization-System

# Install dependencies
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Basic Usage

```bash
# Run with default synthetic data
python main.py

# Run with specific configuration
python main.py --config configs/config.yaml --data synthetic --solver cvxpy

# Run with custom parameters
python main.py --data synthetic --solver pulp --horizon 14 --verbose
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## Features

### Core Capabilities

- **Multi-Objective Optimization**: Minimize cost, maximize coverage, balance workload
- **Advanced Constraints**: Rest periods, consecutive hours, skill requirements, preferences
- **Fairness Metrics**: Workload distribution, Gini coefficient, equity analysis
- **Multiple Solvers**: CVXPY (advanced) and PuLP (alternative)
- **Comprehensive Evaluation**: Business KPIs, optimization metrics, constraint compliance

### Business KPIs

- Service Level Coverage
- Utilization Rate
- Fill Rate
- Overtime Rate
- Cost Efficiency
- Constraint Compliance

### Fairness Metrics

- Workload Variance
- Gini Coefficient
- Max-Min Ratio
- Coefficient of Variation
- Fairness Score

## Architecture

```
src/
├── data/           # Data models and generation
├── optimization/   # Scheduling optimization engines
├── eval/          # Evaluation and metrics
├── viz/           # Visualization utilities
└── utils/          # Common utilities

configs/           # Configuration files
demo/              # Streamlit demo application
scripts/           # Utility scripts
tests/             # Test suite
assets/            # Output artifacts
```

## Data Schema

### Employee Data

```python
{
    "employee_id": "EMP_001",
    "name": "Employee_1",
    "skills": ["cashier", "manager"],
    "hourly_wage": 15.50,
    "max_hours_per_week": 40,
    "min_hours_per_week": 20,
    "availability": {
        "0": [6, 7, 8, 9, 10, 11, 12, 13, 14],  # Monday
        "1": [6, 7, 8, 9, 10, 11, 12, 13, 14],  # Tuesday
        # ... other days
    },
    "preferences": {
        "preferred_shifts": ["morning", "afternoon"],
        "unavailable_days": [6]  # Sunday
    }
}
```

### Shift Data

```python
{
    "shift_id": "SHIFT_001",
    "name": "Morning_1",
    "start_time": 6,
    "end_time": 14,
    "required_skills": ["cashier", "manager"],
    "min_employees": 1,
    "max_employees": 3,
    "priority": 1.0
}
```

## Configuration

The system uses YAML configuration files for flexible parameter management:

```yaml
# configs/config.yaml
data:
  synthetic:
    n_employees: 10
    n_shifts: 14
    random_seed: 42

optimization:
  cvxpy:
    solver: "ECOS"
    objective_type: "minimize_cost"
    fairness_weight: 0.1
    max_solve_time: 300

constraints:
  max_consecutive_hours: 8
  min_rest_hours: 8
  service_level_target: 0.95
```

## API Reference

### Core Classes

#### `SchedulingOptimizer`

Main optimization engine supporting multiple solvers and objectives.

```python
from src.optimization.scheduler import SchedulingOptimizer
from src.data.workforce import SchedulingConfig

config = SchedulingConfig(
    objective_type="minimize_cost",
    fairness_weight=0.1,
    max_solve_time=300
)

optimizer = SchedulingOptimizer(config)
results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon=7)
```

#### `SchedulingEvaluator`

Comprehensive evaluation system for optimization results.

```python
from src.eval.metrics import SchedulingEvaluator

evaluator = SchedulingEvaluator()
evaluation = evaluator.evaluate_solution(results, employees, shifts, config)
```

### Data Generation

```python
from src.data.workforce import generate_synthetic_workforce_data

employees, shifts = generate_synthetic_workforce_data(
    n_employees=10,
    n_shifts=14,
    seed=42
)
```

## Evaluation Metrics

### Business KPIs

- **Service Level**: Percentage of required shifts covered
- **Utilization Rate**: Actual hours vs available capacity
- **Fill Rate**: Shifts filled vs shifts available
- **Overtime Rate**: Hours over 40 per employee
- **Cost Efficiency**: Cost per hour worked

### Fairness Metrics

- **Workload Variance**: Variance in employee hours
- **Gini Coefficient**: Inequality measure (0-1, lower is more fair)
- **Max-Min Ratio**: Ratio of highest to lowest workload
- **Fairness Score**: Composite fairness metric (0-1, higher is more fair)

### Optimization Metrics

- **Objective Value**: Optimized objective function value
- **Solve Time**: Time to find solution
- **Solution Quality**: Relative solution quality score
- **Efficiency Score**: Performance per unit time

## Use Cases

### Retail Operations
- Store staff scheduling with skill requirements
- Holiday and peak season planning
- Multi-location coordination

### Healthcare
- Nurse scheduling with certification requirements
- Shift coverage optimization
- Workload balancing

### Manufacturing
- Production line staffing
- Maintenance crew scheduling
- Quality control coverage

### Service Industries
- Call center staffing
- Restaurant operations
- Security services

## Research Applications

### Fairness in AI
- Bias detection in workforce allocation
- Equity metrics development
- Algorithmic fairness evaluation

### Operations Research
- Constraint satisfaction problems
- Multi-objective optimization
- Integer programming applications

### Business Analytics
- Workforce planning optimization
- Cost-benefit analysis
- Performance measurement

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_scheduler.py
```

## Demo Features

The Streamlit demo provides:

- **Interactive Configuration**: Adjust parameters in real-time
- **Data Visualization**: Workforce and shift analysis
- **Optimization Interface**: Run and compare different solvers
- **Results Dashboard**: Comprehensive metrics and KPIs
- **Schedule Visualization**: Gantt charts and heatmaps
- **Export Capabilities**: Download schedules and reports

## Privacy and Compliance

### Data Protection
- Employee data is anonymized by default
- No PII is stored in logs or outputs
- Synthetic data generation for testing

### Fairness Considerations
- Bias detection in scheduling decisions
- Protected attribute monitoring
- Equal opportunity compliance checks

### Audit Trail
- Complete decision logging
- Constraint violation tracking
- Performance metric history

## Advanced Features

### Scenario Planning
- What-if analysis capabilities
- Sensitivity testing
- Monte Carlo simulations

### Multi-Period Optimization
- Rolling horizon planning
- Seasonal adjustments
- Long-term workforce planning

### Integration Ready
- REST API endpoints (optional)
- Database connectivity
- External system integration

## References

### Optimization Methods
- Linear Programming (LP)
- Mixed Integer Programming (MIP)
- Constraint Satisfaction Problems (CSP)

### Fairness Metrics
- Gini Coefficient
- Demographic Parity
- Equalized Odds

### Business Operations
- Workforce Planning
- Resource Allocation
- Service Level Management

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Support

For questions, issues, or contributions:
- Create an issue in the repository
- Review the documentation
- Check the examples in the demo

---

**Remember**: This is a research/education tool. Always validate results and ensure compliance with local labor laws and regulations before implementing in production systems.
# Staff-Scheduling-Optimization-System
