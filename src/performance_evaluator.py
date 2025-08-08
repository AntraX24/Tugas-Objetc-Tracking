import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

class PerformanceEvaluator:
    def __init__(self):
        self.results = {}
    
    def load_results(self, csv_path):
        """Load tracking results from CSV file"""
        self.df = pd.read_csv(csv_path)
        return self.df
    
    def generate_detailed_analysis(self, output_dir):
        """Generate detailed performance analysis"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Summary statistics
        summary = self.df.groupby('tracker').agg({
            'success_rate': ['mean', 'std'],
            'avg_fps': ['mean', 'std'],
            'avg_iou': ['mean', 'std']
        }).round(3)
        
        print("PERFORMANCE SUMMARY")
        print("="*50)
        print(summary)
        
        # Save summary
        summary.to_csv(output_dir / "performance_summary.csv")
        
        # Generate detailed plots
        self._generate_detailed_plots(output_dir)
        
        # Generate analysis report
        self._generate_analysis_report(output_dir)
    
    def _generate_detailed_plots(self, output_dir):
        """Generate detailed comparison plots"""
        plt.style.use('seaborn-v0_8')
        
        # Create comprehensive comparison
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        
        # 1. Success Rate by Video Type
        success_pivot = self.df.pivot(index='video_name', columns='tracker', values='success_rate')
        success_pivot.plot(kind='bar', ax=axes[0, 0], title='Success Rate by Video Scenario', 
                          color=['#1f77b4', '#ff7f0e'])
        axes[0, 0].set_ylabel('Success Rate (%)')
        axes[0, 0].set_xlabel('Video Scenario')
        axes[0, 0].legend(title='Tracker')
        axes[0, 0].set_ylim(0, 1)
        
        # 2. FPS Performance
        fps_pivot = self.df.pivot(index='video_name', columns='tracker', values='avg_fps')
        fps_pivot.plot(kind='bar', ax=axes[0, 1], title='Processing Speed (FPS)', 
                      color=['#1f77b4', '#ff7f0e'])
        axes[0, 1].set_ylabel('Frames Per Second')
        axes[0, 1].set_xlabel('Video Scenario')
        axes[0, 1].legend(title='Tracker')
        
        # 3. Box plot for Success Rate Distribution
        sns.boxplot(data=self.df, x='tracker', y='success_rate', ax=axes[1, 0])
        axes[1, 0].set_title('Success Rate Distribution')
        axes[1, 0].set_ylabel('Success Rate')
        
        # 4. Box plot for FPS Distribution
        sns.boxplot(data=self.df, x='tracker', y='avg_fps', ax=axes[1, 1])
        axes[1, 1].set_title('FPS Distribution')
        axes[1, 1].set_ylabel('Frames Per Second')
        
        # 5. Correlation Analysis
        if 'avg_iou' in self.df.columns:
            scatter_data = self.df.dropna(subset=['avg_iou'])
            for tracker in ['KCF', 'CSRT']:
                tracker_data = scatter_data[scatter_data['tracker'] == tracker]
                axes[2, 0].scatter(tracker_data['avg_fps'], tracker_data['avg_iou'], 
                                 label=tracker, alpha=0.7, s=100)
            axes[2, 0].set_xlabel('Average FPS')
            axes[2, 0].set_ylabel('Average IoU')
            axes[2, 0].set_title('Speed vs Accuracy Trade-off')
            axes[2, 0].legend()
            axes[2, 0].grid(True, alpha=0.3)
        
        # 6. Processing Time Comparison
        time_pivot = self.df.pivot(index='video_name', columns='tracker', values='avg_processing_time')
        time_pivot.plot(kind='bar', ax=axes[2, 1], title='Average Processing Time', 
                       color=['#1f77b4', '#ff7f0e'])
        axes[2, 1].set_ylabel('Processing Time (seconds)')
        axes[2, 1].set_xlabel('Video Scenario')
        axes[2, 1].legend(title='Tracker')
        
        plt.tight_layout()
        plot_file = output_dir / "detailed_performance_analysis.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        return plot_file
    
    def _generate_analysis_report(self, output_dir):
        """Generate automated analysis report"""
        report = []
        report.append("# OBJECT TRACKING PERFORMANCE ANALYSIS REPORT\n")
        report.append("## Executive Summary\n")
        
        # Calculate overall performance
        kcf_data = self.df[self.df['tracker'] == 'KCF']
        csrt_data = self.df[self.df['tracker'] == 'CSRT']
        
        kcf_avg_success = kcf_data['success_rate'].mean()
        csrt_avg_success = csrt_data['success_rate'].mean()
        kcf_avg_fps = kcf_data['avg_fps'].mean()
        csrt_avg_fps = csrt_data['avg_fps'].mean()
        
        # Performance comparison
        report.append(f"### Overall Performance Comparison:\n")
        report.append(f"- **KCF Average Success Rate**: {kcf_avg_success:.2%}\n")
        report.append(f"- **CSRT Average Success Rate**: {csrt_avg_success:.2%}\n")
        report.append(f"- **KCF Average FPS**: {kcf_avg_fps:.2f}\n")
        report.append(f"- **CSRT Average FPS**: {csrt_avg_fps:.2f}\n\n")
        
        # Winner analysis
        if kcf_avg_success > csrt_avg_success:
            report.append(f"🏆 **KCF** shows higher average success rate (+{(kcf_avg_success-csrt_avg_success)*100:.1f}%)\n")
        else:
            report.append(f"🏆 **CSRT** shows higher average success rate (+{(csrt_avg_success-kcf_avg_success)*100:.1f}%)\n")
        
        if kcf_avg_fps > csrt_avg_fps:
            report.append(f"⚡ **KCF** is faster (+{kcf_avg_fps-csrt_avg_fps:.1f} FPS)\n\n")
        else:
            report.append(f"⚡ **CSRT** is faster (+{csrt_avg_fps-kcf_avg_fps:.1f} FPS)\n\n")
        
        # Scenario-specific analysis
        report.append("## Scenario-Specific Performance:\n")
        
        for scenario in self.df['video_name'].unique():
            scenario_data = self.df[self.df['video_name'] == scenario]
            kcf_scenario = scenario_data[scenario_data['tracker'] == 'KCF']
            csrt_scenario = scenario_data[scenario_data['tracker'] == 'CSRT']
            
            if not kcf_scenario.empty and not csrt_scenario.empty:
                kcf_success = kcf_scenario['success_rate'].iloc[0]
                csrt_success = csrt_scenario['success_rate'].iloc[0]
                kcf_fps = kcf_scenario['avg_fps'].iloc[0]
                csrt_fps = csrt_scenario['avg_fps'].iloc[0]
                
                report.append(f"### {scenario.replace('_', ' ').title()}:\n")
                report.append(f"- KCF: {kcf_success:.2%} success, {kcf_fps:.1f} FPS\n")
                report.append(f"- CSRT: {csrt_success:.2%} success, {csrt_fps:.1f} FPS\n")
                
                if kcf_success > csrt_success:
                    report.append(f"- **Winner**: KCF (better accuracy)\n\n")
                elif csrt_success > kcf_success:
                    report.append(f"- **Winner**: CSRT (better accuracy)\n\n")
                else:
                    report.append(f"- **Tie** in accuracy, KCF faster\n\n")
        
        # Recommendations
        report.append("## Recommendations:\n\n")
        report.append("### When to use KCF:\n")
        report.append("- Real-time applications requiring high frame rates\n")
        report.append("- Simple tracking scenarios with minimal occlusion\n")
        report.append("- Resource-constrained environments\n\n")
        
        report.append("### When to use CSRT:\n")
        report.append("- High-accuracy tracking requirements\n")
        report.append("- Complex scenarios with occlusions\n")
        report.append("- Non-real-time applications prioritizing accuracy\n\n")
        
        # Save report
        report_file = output_dir / "analysis_report.md"
        with open(report_file, 'w') as f:
            f.writelines(report)
        
        print(f"Analysis report saved to: {report_file}")
        return report_file
    
    def compare_with_baseline(self, baseline_metrics):
        """Compare current results with baseline performance"""
        comparison_results = {}
        
        for tracker in ['KCF', 'CSRT']:
            tracker_data = self.df[self.df['tracker'] == tracker]
            current_avg_success = tracker_data['success_rate'].mean()
            current_avg_fps = tracker_data['avg_fps'].mean()
            
            if tracker in baseline_metrics:
                baseline_success = baseline_metrics[tracker]['success_rate']
                baseline_fps = baseline_metrics[tracker]['fps']
                
                comparison_results[tracker] = {
                    'success_improvement': current_avg_success - baseline_success,
                    'fps_improvement': current_avg_fps - baseline_fps,
                    'current_success': current_avg_success,
                    'current_fps': current_avg_fps
                }
        
        return comparison_results

# Example usage
if __name__ == "__main__":
    evaluator = PerformanceEvaluator()
    
    # Load results (assuming CSV exists)
    try:
        df = evaluator.load_results("outputs/tracking_results.csv")
        evaluator.generate_detailed_analysis("analysis_results")
    except FileNotFoundError:
        print("Results CSV not found. Run main tracking first!")