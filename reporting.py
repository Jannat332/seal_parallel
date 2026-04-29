"""
Reporting module for the chatbot system.
Handles JSON report generation and storage.
"""

from typing import Dict, Any, List
import config
import utils


class ReportGenerator:
    """Generates and manages JSON reports."""
    
    def __init__(self):
        self.report_path = config.HALLUCINATION_REPORT_PATH
    
    def append_report(self, report_data: Dict[str, Any]) -> None:
        """Append a report to the hallucination report file."""
        reports = utils.load_json_file(self.report_path)
        
        if not isinstance(reports, list):
            reports = []
        
        reports.append(report_data)
        utils.save_json_file(self.report_path, reports)
    
    def get_reports(self) -> List[Dict[str, Any]]:
        """Get all reports from the file."""
        return utils.load_json_file(self.report_path)
    
    def get_report_count(self) -> int:
        """Get the total number of reports."""
        reports = self.get_reports()
        return len(reports) if isinstance(reports, list) else 0
    
    def calculate_metrics(self) -> Dict[str, Any]:
        """Calculate aggregate metrics from all reports."""
        reports = self.get_reports()
        
        if not reports or not isinstance(reports, list) or len(reports) == 0:
            return {
                "total_queries": 0,
                "avg_confidence": 0.0,
                "avg_hallucination_rate": 0.0,
                "safety_triggers": 0,
                "risk_distribution": {}
            }
        
        total = len(reports)
        
        # Calculate averages
        confidence_sum = sum(r.get("final_confidence", 0.0) for r in reports)
        hallucination_sum = sum(r.get("hallucination_rate", 0.0) for r in reports)
        safety_triggers = sum(1 for r in reports if r.get("safety_flag", False))
        
        # Risk distribution
        risk_dist = {}
        for report in reports:
            risk = report.get("risk_level", "low")
            risk_dist[risk] = risk_dist.get(risk, 0) + 1
        
        return {
            "total_queries": total,
            "avg_confidence": confidence_sum / total if total > 0 else 0.0,
            "avg_hallucination_rate": hallucination_sum / total if total > 0 else 0.0,
            "safety_triggers": safety_triggers,
            "risk_distribution": risk_dist
        }
    
    def clear_reports(self) -> None:
        """Clear all reports."""
        utils.save_json_file(self.report_path, [])


# Global report generator
_report_generator = None

def get_report_generator() -> ReportGenerator:
    """Get the global report generator instance."""
    global _report_generator
    if _report_generator is None:
        _report_generator = ReportGenerator()
    return _report_generator


def append_report(report_data: Dict[str, Any]) -> None:
    """Append a report to the hallucination report."""
    generator = get_report_generator()
    generator.append_report(report_data)


def get_metrics() -> Dict[str, Any]:
    """Get aggregate metrics from all reports."""
    generator = get_report_generator()
    return generator.calculate_metrics()