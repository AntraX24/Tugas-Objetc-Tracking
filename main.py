import cv2
import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from tqdm import tqdm
import argparse

class ObjectTracker:
    def __init__(self):
        self.trackers = {
            'KCF': cv2.TrackerKCF_create,
            'CSRT': cv2.TrackerCSRT_create
        }
        self.results = {}
        
    def calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union (IoU) of two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def track_video(self, video_path, tracker_type, output_path=None, ground_truth_bboxes=None):
        """Track objects in video using specified tracker"""
        print(f"\nTracking with {tracker_type} on {video_path}")
        
        # Initialize tracker
        tracker = self.trackers[tracker_type]()
        
        # Open video
        video = cv2.VideoCapture(str(video_path))
        if not video.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(video.get(cv2.CAP_PROP_FPS))
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Initialize video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Read first frame and select ROI
        success, frame = video.read()
        if not success:
            raise ValueError("Could not read first frame")
        
        print("Please select the object to track...")
        bbox = cv2.selectROI("Select Object to Track", frame, False)
        cv2.destroyWindow("Select Object to Track")
        
        # Initialize tracker
        tracker.init(frame, bbox)
        
        # Tracking metrics
        processing_times = []
        ious = []
        successful_frames = 0
        
        # Process video frames
        frame_idx = 0
        pbar = tqdm(total=total_frames, desc=f"{tracker_type} Tracking")
        
        while True:
            success, frame = video.read()
            if not success:
                break
            
            # Start timing
            start_time = time.time()
            
            # Update tracker
            success, bbox = tracker.update(frame)
            
            # End timing
            end_time = time.time()
            processing_times.append(end_time - start_time)
            
            if success:
                successful_frames += 1
                
                # Draw bounding box
                (x, y, w, h) = [int(i) for i in bbox]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Calculate IoU if ground truth available
                if ground_truth_bboxes and frame_idx < len(ground_truth_bboxes):
                    iou = self.calculate_iou(bbox, ground_truth_bboxes[frame_idx])
                    ious.append(iou)
                
                # Add tracker info
                cv2.putText(frame, f"{tracker_type} Tracker", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # Tracking failed
                cv2.putText(frame, f"{tracker_type} - TRACKING FAILED", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Write frame to output video
            if writer:
                writer.write(frame)
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        
        # Cleanup
        video.release()
        if writer:
            writer.release()
        
        # Calculate metrics
        avg_processing_time = np.mean(processing_times) if processing_times else 0
        avg_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
        success_rate = successful_frames / total_frames if total_frames > 0 else 0
        avg_iou = np.mean(ious) if ious else None
        
        metrics = {
            'tracker': tracker_type,
            'video': str(video_path),
            'total_frames': total_frames,
            'successful_frames': successful_frames,
            'success_rate': success_rate,
            'avg_processing_time': avg_processing_time,
            'avg_fps': avg_fps,
            'avg_iou': avg_iou
        }
        
        return metrics
    
    def compare_trackers(self, video_paths, output_dir):
        """Compare KCF and CSRT trackers on multiple videos"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        all_results = []
        
        for video_path in video_paths:
            video_path = Path(video_path)
            video_name = video_path.stem
            
            print(f"\n{'='*50}")
            print(f"Processing video: {video_name}")
            print(f"{'='*50}")
            
            for tracker_type in ['KCF', 'CSRT']:
                output_video = output_dir / f"{video_name}_{tracker_type.lower()}_result.mp4"
                
                try:
                    metrics = self.track_video(
                        video_path, 
                        tracker_type, 
                        output_video
                    )
                    metrics['video_name'] = video_name
                    all_results.append(metrics)
                    
                    # Print results
                    print(f"\n{tracker_type} Results:")
                    print(f"Success Rate: {metrics['success_rate']:.2%}")
                    print(f"Average FPS: {metrics['avg_fps']:.2f}")
                    if metrics['avg_iou']:
                        print(f"Average IoU: {metrics['avg_iou']:.3f}")
                    
                except Exception as e:
                    print(f"Error tracking with {tracker_type}: {e}")
        
        # Save results to CSV
        if all_results:
            df = pd.DataFrame(all_results)
            results_file = output_dir / "tracking_results.csv"
            df.to_csv(results_file, index=False)
            print(f"\nResults saved to: {results_file}")
            
            # Generate comparison plots
            self.generate_plots(df, output_dir)
        
        return all_results
    
    def generate_plots(self, df, output_dir):
        """Generate comparison plots"""
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Success Rate Comparison
        success_data = df.pivot(index='video_name', columns='tracker', values='success_rate')
        success_data.plot(kind='bar', ax=axes[0, 0], title='Success Rate Comparison')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45)
        
        # FPS Comparison
        fps_data = df.pivot(index='video_name', columns='tracker', values='avg_fps')
        fps_data.plot(kind='bar', ax=axes[0, 1], title='Average FPS Comparison')
        axes[0, 1].set_ylabel('FPS')
        axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45)
        
        # IoU Comparison (if available)
        if 'avg_iou' in df.columns and not df['avg_iou'].isna().all():
            iou_data = df.pivot(index='video_name', columns='tracker', values='avg_iou')
            iou_data.plot(kind='bar', ax=axes[1, 0], title='Average IoU Comparison')
            axes[1, 0].set_ylabel('IoU')
            axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45)
        
        # Processing Time Comparison
        time_data = df.pivot(index='video_name', columns='tracker', values='avg_processing_time')
        time_data.plot(kind='bar', ax=axes[1, 1], title='Average Processing Time Comparison')
        axes[1, 1].set_ylabel('Processing Time (s)')
        axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45)
        
        plt.tight_layout()
        plot_file = output_dir / "comparison_plots.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Plots saved to: {plot_file}")

def main():
    parser = argparse.ArgumentParser(description='Object Tracking Comparison')
    parser.add_argument('--videos', nargs='+', required=True, 
                       help='Paths to input videos')
    parser.add_argument('--output', default='outputs', 
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Initialize tracker
    tracker_app = ObjectTracker()
    
    # Run comparison
    results = tracker_app.compare_trackers(args.videos, args.output)
    
    print("\n" + "="*50)
    print("TRACKING COMPARISON COMPLETED")
    print("="*50)

if __name__ == "__main__":
    # For testing without command line arguments
    video_paths = [
        "videos/scale_change.mp4",
        "videos/occlusion.mp4", 
        "videos/lighting_change.mp4"
    ]
    
    # Uncomment to run with predefined videos
    tracker_app = ObjectTracker()
    results = tracker_app.compare_trackers(video_paths, "outputs")