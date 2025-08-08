import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from datetime import datetime

class VideoProcessor:
    """Utility class for video processing operations"""
    
    @staticmethod
    def get_video_info(video_path):
        """Get detailed video information"""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        
        info = {
            'path': str(video_path),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration_seconds': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS),
            'codec': cap.get(cv2.CAP_PROP_FOURCC)
        }
        
        cap.release()
        return info
    
    @staticmethod
    def resize_video(input_path, output_path, target_width=640):
        """Resize video while maintaining aspect ratio"""
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")
        
        # Get original dimensions
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate new dimensions
        aspect_ratio = original_height / original_width
        target_height = int(target_width * aspect_ratio)
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (target_width, target_height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            resized_frame = cv2.resize(frame, (target_width, target_height))
            writer.write(resized_frame)
            frame_count += 1
        
        cap.release()
        writer.release()
        
        print(f"Video resized: {original_width}x{original_height} -> {target_width}x{target_height}")
        print(f"Processed {frame_count} frames")
        
        return output_path
    
    @staticmethod
    def extract_frames(video_path, output_dir, interval=30):
        """Extract frames from video at specified intervals"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        cap = cv2.VideoCapture(str(video_path))
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % interval == 0:
                filename = output_dir / f"frame_{saved_count:04d}.jpg"
                cv2.imwrite(str(filename), frame)
                saved_count += 1
            
            frame_count += 1
        
        cap.release()
        print(f"Extracted {saved_count} frames to {output_dir}")
        return saved_count

class BenchmarkTools:
    """Tools for benchmarking tracker performance"""
    
    def __init__(self):
        self.benchmark_results = []
    
    def benchmark_tracker(self, tracker_type, video_path, num_runs=3):
        """Benchmark a tracker multiple times for consistent results"""
        results = []
        
        for run in range(num_runs):
            print(f"Benchmarking {tracker_type} - Run {run + 1}/{num_runs}")
            
            # Initialize tracker
            if tracker_type.upper() == 'KCF':
                tracker = cv2.TrackerKCF_create()
            elif tracker_type.upper() == 'CSRT':
                tracker = cv2.TrackerCSRT_create()
            else:
                raise ValueError(f"Unknown tracker type: {tracker_type}")
            
            # Load video
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                continue
            
            # Get first frame for initialization
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Use center region as default ROI for benchmarking
            h, w = frame.shape[:2]
            bbox = (w//4, h//4, w//2, h//2)  # Center quarter of the frame
            
            # Initialize tracker
            tracker.init(frame, bbox)
            
            # Benchmark tracking
            start_time = time.time()
            frame_count = 0
            successful_tracks = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                success, bbox = tracker.update(frame)
                if success:
                    successful_tracks += 1
                
                frame_count += 1
            
            end_time = time.time()
            total_time = end_time - start_time
            
            # Calculate metrics
            avg_fps = frame_count / total_time if total_time > 0 else 0
            success_rate = successful_tracks / frame_count if frame_count > 0 else 0
            
            results.append({
                'run': run + 1,
                'total_time': total_time,
                'frame_count': frame_count,
                'successful_tracks': successful_tracks,
                'avg_fps': avg_fps,
                'success_rate': success_rate
            })
            
            cap.release()
        
        # Calculate average results
        if results:
            avg_results = {
                'tracker': tracker_type,
                'video': str(video_path),
                'avg_fps': np.mean([r['avg_fps'] for r in results]),
                'avg_success_rate': np.mean([r['success_rate'] for r in results]),
                'std_fps': np.std([r['avg_fps'] for r in results]),
                'std_success_rate': np.std([r['success_rate'] for r in results]),
                'runs': results
            }
            
            self.benchmark_results.append(avg_results)
            return avg_results
        
        return None
    
    def save_benchmark_results(self, output_path):
        """Save benchmark results to JSON file"""
        with open(output_path, 'w') as f:
            json.dump(self.benchmark_results, f, indent=2)
        
        print(f"Benchmark results saved to: {output_path}")

class VisualizationTools:
    """Tools for creating visualizations and reports"""
    
    @staticmethod
    def create_comparison_table(results_df, output_path):
        """Create a formatted comparison table"""
        # Group by tracker and calculate summary statistics
        summary = results_df.groupby('tracker').agg({
            'success_rate': ['mean', 'std', 'min', 'max'],
            'avg_fps': ['mean', 'std', 'min', 'max'],
            'avg_processing_time': ['mean', 'std', 'min', 'max']
        }).round(3)
        
        # Create formatted table
        table_html = summary.to_html(classes='table table-striped')
        
        # Save as HTML
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Object Tracking Performance Comparison</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .table {{ border-collapse: collapse; width: 100%; }}
                .table th, .table td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
                .table th {{ background-color: #f2f2f2; }}
                .table-striped tr:nth-child(even) {{ background-color: #f9f9f9; }}
                h1 {{ color: #333; }}
            </style>
        </head>
        <body>
            <h1>Object Tracking Performance Comparison</h1>
            <h2>Summary Statistics</h2>
            {table_html}
            <p><em>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</em></p>
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Comparison table saved to: {output_path}")
    
    @staticmethod
    def create_tracker_comparison_chart(results_df, output_path):
        """Create a comprehensive comparison chart"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Set style
        plt.style.use('seaborn-v0_8')
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        
        # 1. Average Success Rate
        success_data = results_df.groupby(['tracker', 'video_name'])['success_rate'].mean().unstack()
        success_data.plot(kind='bar', ax=axes[0,0], color=colors[:len(success_data.columns)])
        axes[0,0].set_title('Average Success Rate by Scenario', fontsize=14, fontweight='bold')
        axes[0,0].set_ylabel('Success Rate')
        axes[0,0].set_xlabel('Tracker')
        axes[0,0].legend(title='Video Scenario')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Average FPS
        fps_data = results_df.groupby(['tracker', 'video_name'])['avg_fps'].mean().unstack()
        fps_data.plot(kind='bar', ax=axes[0,1], color=colors[:len(fps_data.columns)])
        axes[0,1].set_title('Average Processing Speed (FPS)', fontsize=14, fontweight='bold')
        axes[0,1].set_ylabel('Frames Per Second')
        axes[0,1].set_xlabel('Tracker')
        axes[0,1].legend(title='Video Scenario')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Processing Time Distribution
        processing_data = results_df.groupby(['tracker', 'video_name'])['avg_processing_time'].mean().unstack()
        processing_data.plot(kind='bar', ax=axes[1,0], color=colors[:len(processing_data.columns)])
        axes[1,0].set_title('Average Processing Time per Frame', fontsize=14, fontweight='bold')
        axes[1,0].set_ylabel('Processing Time (seconds)')
        axes[1,0].set_xlabel('Tracker')
        axes[1,0].legend(title='Video Scenario')
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. Overall Performance Radar Chart (if multiple metrics available)
        overall_data = results_df.groupby('tracker').agg({
            'success_rate': 'mean',
            'avg_fps': 'mean'
        })
        
        # Normalize data for radar chart
        normalized_success = overall_data['success_rate'] / overall_data['success_rate'].max()
        normalized_fps = overall_data['avg_fps'] / overall_data['avg_fps'].max()
        
        trackers = overall_data.index
        x_pos = np.arange(len(trackers))
        
        axes[1,1].bar(x_pos - 0.2, normalized_success, 0.4, label='Normalized Success Rate', color=colors[0])
        axes[1,1].bar(x_pos + 0.2, normalized_fps, 0.4, label='Normalized FPS', color=colors[1])
        axes[1,1].set_title('Overall Performance Comparison', fontsize=14, fontweight='bold')
        axes[1,1].set_ylabel('Normalized Score')
        axes[1,1].set_xlabel('Tracker')
        axes[1,1].set_xticks(x_pos)
        axes[1,1].set_xticklabels(trackers)
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Comparison chart saved to: {output_path}")

def setup_project_structure(base_dir="object_tracking_project"):
    """Setup project directory structure"""
    base_path = Path(base_dir)
    
    directories = [
        "videos",
        "outputs/kcf_results",
        "outputs/csrt_results", 
        "analysis_results",
        "benchmarks",
        "documentation"
    ]
    
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    print(f"\nProject structure created in: {base_path.absolute()}")
    return base_path

if __name__ == "__main__":
    # Setup project structure
    project_path = setup_project_structure()
    
    # Example usage of utilities
    print("\nUtility functions ready!")
    print("Available tools:")
    print("- VideoProcessor: video info, resizing, frame extraction")
    print("- BenchmarkTools: performance benchmarking")  
    print("- VisualizationTools: charts and reports")