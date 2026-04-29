"""
Dashboard visualization module for the chatbot system.
Displays metrics and charts using matplotlib.
"""

from typing import Dict, Any, List, Optional
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for compatibility
import matplotlib.pyplot as plt
import reporting


class Dashboard:
    """Dashboard for visualizing system metrics."""
    
    def __init__(self):
        self.report_gen = reporting.get_report_generator()
    
    def show_dashboard(self) -> None:
        """Display the main dashboard with all metrics and charts."""
        metrics = self.report_gen.calculate_metrics()
        
        print("\n" + "="*60)
        print("  DASHBOARD METRICS")
        print("="*60)
        print(f"  Total Queries: {metrics['total_queries']}")
        print(f"  Avg Confidence: {metrics['avg_confidence']:.2%}")
        print(f"  Avg Hallucination Rate: {metrics['avg_hallucination_rate']:.2%}")
        print(f"  Safety Triggers: {metrics['safety_triggers']}")
        print(f"  Risk Distribution: {metrics['risk_distribution']}")
        print("="*60 + "\n")
        
        # Generate charts if there's data
        if metrics['total_queries'] > 0:
            self._plot_risk_distribution(metrics['risk_distribution'])
            self._plot_confidence_over_time()
            self._plot_hallucination_over_time()
            print("[Dashboard] Charts saved to data/ directory.")
        else:
            print("[Dashboard] No data available for charts.")
    
    def _plot_risk_distribution(self, risk_dist: Dict[str, int]) -> None:
        """Plot risk distribution as a bar chart."""
        if not risk_dist:
            return
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        risks = ["low", "medium", "high", "critical"]
        counts = [risk_dist.get(r, 0) for r in risks]
        
        ax.bar(risks, counts, color='steelblue')
        ax.set_xlabel('Risk Level')
        ax.set_ylabel('Count')
        ax.set_title('Risk Distribution')
        
        plt.tight_layout()
        plt.savefig('data/risk_distribution.png', dpi=100)
        plt.close()
    
    def _plot_confidence_over_time(self) -> None:
        """Plot confidence scores over time as a line chart."""
        reports = self.report_gen.get_reports()
        
        if not reports or not isinstance(reports, list):
            return
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Extract confidence values
        confidences = [r.get("final_confidence", 0.0) for r in reports]
        query_ids = list(range(1, len(confidences) + 1))
        
        ax.plot(query_ids, confidences, marker='o', linestyle='-', color='steelblue')
        ax.set_xlabel('Query ID')
        ax.set_ylabel('Confidence')
        ax.set_title('Confidence Over Time')
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('data/confidence_over_time.png', dpi=100)
        plt.close()
    
    def _plot_hallucination_over_time(self) -> None:
        """Plot hallucination rates over time as a line chart."""
        reports = self.report_gen.get_reports()
        
        if not reports or not isinstance(reports, list):
            return
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Extract hallucination rates
        rates = [r.get("hallucination_rate", 0.0) for r in reports]
        query_ids = list(range(1, len(rates) + 1))
        
        ax.plot(query_ids, rates, marker='o', linestyle='-', color='crimson')
        ax.set_xlabel('Query ID')
        ax.set_ylabel('Hallucination Rate')
        ax.set_title('Hallucination Rate Over Time')
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('data/hallucination_over_time.png', dpi=100)
        plt.close()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of current dashboard state."""
        return self.report_gen.calculate_metrics()


# Global dashboard instance
_dashboard_instance = None

def get_dashboard() -> Dashboard:
    """Get the global dashboard instance."""
    global _dashboard_instance
    if _dashboard_instance is None:
        _dashboard_instance = Dashboard()
    return _dashboard_instance


def show_dashboard() -> None:
    """Show the main dashboard."""
    dashboard = get_dashboard()
    dashboard.show_dashboard()