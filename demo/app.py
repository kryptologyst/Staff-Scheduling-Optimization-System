"""
Interactive Staff Scheduling Demo

This Streamlit application provides an interactive interface for the staff scheduling
optimization system, allowing users to explore different configurations and visualize results.

DISCLAIMER: This is an experimental research/education tool. Do not use for automated
decision-making without human review and validation.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.workforce import Employee, SchedulingConfig, Shift, generate_synthetic_workforce_data
from eval.metrics import SchedulingEvaluator
from optimization.scheduler import SchedulingOptimizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Staff Scheduling System",
    page_icon="📅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📅 Staff Scheduling Optimization System</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <strong>⚠️ DISCLAIMER:</strong> This is an experimental research/education tool. 
        Do not use for automated decision-making without human review and validation.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data generation parameters
        st.subheader("📊 Data Parameters")
        n_employees = st.slider("Number of Employees", 3, 20, 10)
        n_shifts = st.slider("Number of Shifts", 5, 20, 14)
        planning_horizon = st.slider("Planning Horizon (days)", 3, 14, 7)
        
        # Optimization parameters
        st.subheader("🎯 Optimization Parameters")
        objective_type = st.selectbox(
            "Objective Type",
            ["minimize_cost", "maximize_coverage", "balance_workload"],
            index=0
        )
        fairness_weight = st.slider("Fairness Weight", 0.0, 1.0, 0.1, 0.1)
        max_solve_time = st.slider("Max Solve Time (seconds)", 30, 600, 300)
        
        # Constraints
        st.subheader("📋 Constraints")
        max_consecutive_hours = st.slider("Max Consecutive Hours", 4, 12, 8)
        min_rest_hours = st.slider("Min Rest Hours", 4, 16, 8)
        service_level_target = st.slider("Service Level Target", 0.5, 1.0, 0.95, 0.05)
        
        # Solver selection
        st.subheader("🔧 Solver")
        solver_type = st.selectbox("Solver Type", ["cvxpy", "pulp"], index=0)
        
        # Generate data button
        if st.button("🔄 Generate New Data", type="primary"):
            st.session_state.generate_new_data = True
    
    # Generate or load data
    if 'generate_new_data' in st.session_state or 'employees' not in st.session_state:
        with st.spinner("Generating synthetic workforce data..."):
            employees, shifts = generate_synthetic_workforce_data(
                n_employees=n_employees,
                n_shifts=n_shifts,
                seed=42
            )
            st.session_state.employees = employees
            st.session_state.shifts = shifts
            st.session_state.generate_new_data = False
    
    employees = st.session_state.employees
    shifts = st.session_state.shifts
    
    # Create configuration
    config = SchedulingConfig(
        objective_type=objective_type,
        fairness_weight=fairness_weight,
        max_solve_time=max_solve_time,
        max_consecutive_hours=max_consecutive_hours,
        min_rest_hours=min_rest_hours,
        service_level_target=service_level_target
    )
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏠 Overview", "⚡ Optimization", "📊 Results", "📈 Analytics", "📋 Schedule"
    ])
    
    with tab1:
        show_overview(employees, shifts, config)
    
    with tab2:
        results = show_optimization(employees, shifts, config, solver_type, planning_horizon)
        st.session_state.results = results
    
    with tab3:
        if 'results' in st.session_state and st.session_state.results["status"] == "SUCCESS":
            show_results(st.session_state.results, employees, shifts, config)
        else:
            st.warning("Please run optimization first in the Optimization tab.")
    
    with tab4:
        if 'results' in st.session_state and st.session_state.results["status"] == "SUCCESS":
            show_analytics(st.session_state.results, employees, shifts, config)
        else:
            st.warning("Please run optimization first in the Optimization tab.")
    
    with tab5:
        if 'results' in st.session_state and st.session_state.results["status"] == "SUCCESS":
            show_schedule(st.session_state.results)
        else:
            st.warning("Please run optimization first in the Optimization tab.")


def show_overview(employees: List[Employee], shifts: List[Shift], config: SchedulingConfig):
    """Show overview of the workforce and configuration."""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👥 Workforce Overview")
        
        # Employee summary
        emp_data = []
        for emp in employees:
            emp_data.append({
                "ID": emp.employee_id,
                "Name": emp.name,
                "Skills": ", ".join(emp.skills),
                "Wage": f"${emp.hourly_wage:.2f}",
                "Max Hours": emp.max_hours_per_week,
                "Min Hours": emp.min_hours_per_week
            })
        
        emp_df = pd.DataFrame(emp_data)
        st.dataframe(emp_df, use_container_width=True)
        
        # Skills distribution
        all_skills = []
        for emp in employees:
            all_skills.extend(emp.skills)
        
        if all_skills:
            skills_df = pd.DataFrame({"Skill": all_skills})
            skills_count = skills_df["Skill"].value_counts()
            
            fig = px.bar(
                x=skills_count.index,
                y=skills_count.values,
                title="Skills Distribution",
                labels={"x": "Skill", "y": "Count"}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🕐 Shifts Overview")
        
        # Shift summary
        shift_data = []
        for shift in shifts:
            duration = shift.end_time - shift.start_time if shift.end_time > shift.start_time else 24 - shift.start_time + shift.end_time
            shift_data.append({
                "ID": shift.shift_id,
                "Name": shift.name,
                "Start": f"{shift.start_time:02d}:00",
                "End": f"{shift.end_time:02d}:00",
                "Duration": f"{duration}h",
                "Min Staff": shift.min_employees,
                "Max Staff": shift.max_employees,
                "Priority": shift.priority
            })
        
        shift_df = pd.DataFrame(shift_data)
        st.dataframe(shift_df, use_container_width=True)
        
        # Shift duration distribution
        durations = []
        for shift in shifts:
            duration = shift.end_time - shift.start_time if shift.end_time > shift.start_time else 24 - shift.start_time + shift.end_time
            durations.append(duration)
        
        fig = px.histogram(
            x=durations,
            title="Shift Duration Distribution",
            labels={"x": "Duration (hours)", "y": "Count"},
            nbins=10
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Configuration summary
    st.subheader("⚙️ Current Configuration")
    config_cols = st.columns(4)
    
    with config_cols[0]:
        st.metric("Objective", config.objective_type)
        st.metric("Fairness Weight", f"{config.fairness_weight:.1%}")
    
    with config_cols[1]:
        st.metric("Max Consecutive Hours", config.max_consecutive_hours)
        st.metric("Min Rest Hours", config.min_rest_hours)
    
    with config_cols[2]:
        st.metric("Service Level Target", f"{config.service_level_target:.1%}")
        st.metric("Max Solve Time", f"{config.max_solve_time}s")
    
    with config_cols[3]:
        st.metric("Total Employees", len(employees))
        st.metric("Total Shifts", len(shifts))


def show_optimization(
    employees: List[Employee], 
    shifts: List[Shift], 
    config: SchedulingConfig,
    solver_type: str,
    planning_horizon: int
) -> Dict[str, Any]:
    """Show optimization interface and run optimization."""
    
    st.subheader("⚡ Run Optimization")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.write("Click the button below to run the staff scheduling optimization:")
        
        if st.button("🚀 Run Optimization", type="primary", use_container_width=True):
            with st.spinner("Running optimization..."):
                optimizer = SchedulingOptimizer(config)
                
                if solver_type == "cvxpy":
                    results = optimizer.optimize_cvxpy(employees, shifts, planning_horizon)
                else:
                    results = optimizer.optimize_pulp(employees, shifts, planning_horizon)
                
                if results["status"] == "SUCCESS":
                    st.success("✅ Optimization completed successfully!")
                    return results
                else:
                    st.error(f"❌ Optimization failed: {results.get('message', 'Unknown error')}")
                    return results
    
    with col2:
        st.subheader("📊 Quick Stats")
        st.metric("Employees", len(employees))
        st.metric("Shifts", len(shifts))
        st.metric("Planning Days", planning_horizon)
        st.metric("Total Variables", len(employees) * len(shifts) * planning_horizon)
    
    return {"status": "PENDING"}


def show_results(results: Dict[str, Any], employees: List[Employee], shifts: List[Shift], config: SchedulingConfig):
    """Show optimization results and evaluation metrics."""
    
    st.subheader("📊 Optimization Results")
    
    # Evaluate the solution
    evaluator = SchedulingEvaluator()
    evaluation = evaluator.evaluate_solution(results, employees, shifts, config.model_dump())
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Overall Score", f"{evaluation['overall_score']:.3f}")
        st.metric("Service Level", f"{evaluation['business_kpis']['service_level']:.1%}")
    
    with col2:
        st.metric("Total Cost", f"${evaluation['business_kpis']['total_cost']:.2f}")
        st.metric("Total Hours", f"{evaluation['business_kpis']['total_hours']:.1f}")
    
    with col3:
        st.metric("Fairness Score", f"{evaluation['fairness_metrics']['fairness_score']:.3f}")
        st.metric("Utilization Rate", f"{evaluation['business_kpis']['utilization_rate']:.1%}")
    
    with col4:
        st.metric("Solve Time", f"{evaluation['optimization_metrics']['solve_time']:.2f}s")
        st.metric("Compliance Rate", f"{evaluation['constraint_metrics']['compliance_rate']:.1%}")
    
    # Detailed metrics
    st.subheader("📈 Detailed Metrics")
    
    metrics_cols = st.columns(2)
    
    with metrics_cols[0]:
        st.write("**Business KPIs**")
        kpis = evaluation["business_kpis"]
        for key, value in kpis.items():
            if isinstance(value, float):
                if "rate" in key or "level" in key:
                    st.write(f"- {key.replace('_', ' ').title()}: {value:.1%}")
                elif "cost" in key:
                    st.write(f"- {key.replace('_', ' ').title()}: ${value:.2f}")
                else:
                    st.write(f"- {key.replace('_', ' ').title()}: {value:.2f}")
    
    with metrics_cols[1]:
        st.write("**Fairness Metrics**")
        fairness = evaluation["fairness_metrics"]
        for key, value in fairness.items():
            if isinstance(value, float):
                if "score" in key:
                    st.write(f"- {key.replace('_', ' ').title()}: {value:.3f}")
                else:
                    st.write(f"- {key.replace('_', ' ').title()}: {value:.2f}")


def show_analytics(results: Dict[str, Any], employees: List[Employee], shifts: List[Shift], config: SchedulingConfig):
    """Show analytics and visualizations."""
    
    st.subheader("📈 Analytics Dashboard")
    
    schedule_df = results["schedule"]
    
    # Workload distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👥 Workload Distribution")
        
        workload = schedule_df.groupby("employee_id")["duration_hours"].sum().reset_index()
        workload = workload.merge(
            pd.DataFrame([{"employee_id": emp.employee_id, "name": emp.name} for emp in employees]),
            on="employee_id"
        )
        
        fig = px.bar(
            workload,
            x="name",
            y="duration_hours",
            title="Hours per Employee",
            labels={"duration_hours": "Total Hours", "name": "Employee"}
        )
        fig.update_xaxis(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💰 Cost Analysis")
        
        cost_by_employee = schedule_df.groupby("employee_id")["cost"].sum().reset_index()
        cost_by_employee = cost_by_employee.merge(
            pd.DataFrame([{"employee_id": emp.employee_id, "name": emp.name} for emp in employees]),
            on="employee_id"
        )
        
        fig = px.pie(
            cost_by_employee,
            values="cost",
            names="name",
            title="Cost Distribution by Employee"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Shift coverage heatmap
    st.subheader("🔥 Shift Coverage Heatmap")
    
    # Create coverage matrix
    coverage_data = []
    for _, row in schedule_df.iterrows():
        coverage_data.append({
            "Employee": row["employee_name"],
            "Shift": row["shift_name"],
            "Day": f"Day {row['day']}",
            "Assigned": 1
        })
    
    if coverage_data:
        coverage_df = pd.DataFrame(coverage_data)
        coverage_pivot = coverage_df.pivot_table(
            index="Employee",
            columns=["Shift", "Day"],
            values="Assigned",
            fill_value=0
        )
        
        fig = px.imshow(
            coverage_pivot.values,
            x=coverage_pivot.columns,
            y=coverage_pivot.index,
            title="Shift Assignment Heatmap",
            color_continuous_scale="Blues"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Time series analysis
    st.subheader("⏰ Schedule Timeline")
    
    timeline_data = []
    for _, row in schedule_df.iterrows():
        timeline_data.append({
            "Employee": row["employee_name"],
            "Start": f"Day {row['day']} {row['start_time']:02d}:00",
            "End": f"Day {row['day']} {row['end_time']:02d}:00",
            "Shift": row["shift_name"],
            "Duration": row["duration_hours"]
        })
    
    timeline_df = pd.DataFrame(timeline_data)
    timeline_df["Start"] = pd.to_datetime(timeline_df["Start"], format="Day %d %H:%M")
    timeline_df["End"] = pd.to_datetime(timeline_df["End"], format="Day %d %H:%M")
    
    fig = px.timeline(
        timeline_df,
        x_start="Start",
        x_end="End",
        y="Employee",
        color="Shift",
        title="Schedule Timeline"
    )
    st.plotly_chart(fig, use_container_width=True)


def show_schedule(results: Dict[str, Any]):
    """Show detailed schedule table."""
    
    st.subheader("📋 Detailed Schedule")
    
    schedule_df = results["schedule"]
    
    if not schedule_df.empty:
        # Add filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            employees_filter = st.multiselect(
                "Filter by Employee",
                options=schedule_df["employee_name"].unique(),
                default=schedule_df["employee_name"].unique()
            )
        
        with col2:
            shifts_filter = st.multiselect(
                "Filter by Shift",
                options=schedule_df["shift_name"].unique(),
                default=schedule_df["shift_name"].unique()
            )
        
        with col3:
            days_filter = st.multiselect(
                "Filter by Day",
                options=sorted(schedule_df["day"].unique()),
                default=sorted(schedule_df["day"].unique())
            )
        
        # Apply filters
        filtered_df = schedule_df[
            (schedule_df["employee_name"].isin(employees_filter)) &
            (schedule_df["shift_name"].isin(shifts_filter)) &
            (schedule_df["day"].isin(days_filter))
        ]
        
        # Display schedule
        st.dataframe(
            filtered_df,
            use_container_width=True,
            column_config={
                "employee_id": "Employee ID",
                "employee_name": "Employee",
                "shift_id": "Shift ID",
                "shift_name": "Shift",
                "day": "Day",
                "start_time": "Start Time",
                "end_time": "End Time",
                "duration_hours": "Duration (h)",
                "cost": "Cost ($)"
            }
        )
        
        # Summary statistics
        st.subheader("📊 Schedule Summary")
        
        summary_cols = st.columns(4)
        
        with summary_cols[0]:
            st.metric("Total Assignments", len(filtered_df))
        
        with summary_cols[1]:
            st.metric("Total Hours", f"{filtered_df['duration_hours'].sum():.1f}")
        
        with summary_cols[2]:
            st.metric("Total Cost", f"${filtered_df['cost'].sum():.2f}")
        
        with summary_cols[3]:
            st.metric("Avg Cost/Hour", f"${filtered_df['cost'].sum() / filtered_df['duration_hours'].sum():.2f}")
        
        # Download option
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Schedule (CSV)",
            data=csv,
            file_name="staff_schedule.csv",
            mime="text/csv"
        )
    else:
        st.warning("No schedule data available.")


if __name__ == "__main__":
    main()
