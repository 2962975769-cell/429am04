import os
import csv
import time
from datetime import datetime, timedelta
from collections import defaultdict, deque
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Heatmap generation will be disabled.")


class FocusDataLogger:
    def __init__(self, log_path=None, log_interval=10):
        if log_path is None:
            log_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'focus_log.csv')
        
        self.log_path = log_path
        self.log_interval = log_interval
        
        self.last_log_time = 0
        self.is_running = False
        
        self.recent_data = deque(maxlen=100)
        
        self._ensure_log_file()
    
    def _ensure_log_file(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        
        if not os.path.exists(self.log_path):
            with open(self.log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'date', 'time',
                    'fatigue_score', 'fatigue_level',
                    'distraction_score', 'distraction_level',
                    'app_category', 'focus_score',
                    'gaze_direction', 'total_blinks', 'total_yawns'
                ])
    
    def log_data(self, fatigue_status, distraction_status, window_status, gaze_direction):
        current_time = time.time()
        
        if current_time - self.last_log_time < self.log_interval:
            return
        
        self.last_log_time = current_time
        
        timestamp = datetime.now()
        date_str = timestamp.strftime('%Y-%m-%d')
        time_str = timestamp.strftime('%H:%M:%S')
        
        log_entry = {
            'timestamp': timestamp.isoformat(),
            'date': date_str,
            'time': time_str,
            'fatigue_score': fatigue_status.get('fatigue_score', 0.0),
            'fatigue_level': fatigue_status.get('fatigue_level', 'normal'),
            'distraction_score': distraction_status.get('distraction_score', 0.0),
            'distraction_level': distraction_status.get('distraction_level', 'focused'),
            'app_category': window_status.get('current_app_category', 'unknown'),
            'focus_score': window_status.get('focus_score', 0.0),
            'gaze_direction': gaze_direction,
            'total_blinks': fatigue_status.get('total_blinks', 0),
            'total_yawns': fatigue_status.get('total_yawns', 0)
        }
        
        with open(self.log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'timestamp', 'date', 'time',
                'fatigue_score', 'fatigue_level',
                'distraction_score', 'distraction_level',
                'app_category', 'focus_score',
                'gaze_direction', 'total_blinks', 'total_yawns'
            ])
            writer.writerow(log_entry)
        
        self.recent_data.append(log_entry)
    
    def get_recent_data(self, minutes=30):
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        recent = []
        
        for entry in self.recent_data:
            try:
                entry_time = datetime.fromisoformat(entry['timestamp'])
                if entry_time >= cutoff_time:
                    recent.append(entry)
            except:
                continue
        
        return recent
    
    def get_daily_stats(self, date=None):
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        
        if not os.path.exists(self.log_path):
            return None
        
        daily_data = []
        with open(self.log_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['date'] == date:
                    daily_data.append(row)
        
        if not daily_data:
            return None
        
        focus_scores = [float(row['focus_score']) for row in daily_data]
        fatigue_scores = [float(row['fatigue_score']) for row in daily_data]
        distraction_scores = [float(row['distraction_score']) for row in daily_data]
        
        app_categories = defaultdict(int)
        for row in daily_data:
            app_categories[row['app_category']] += 1
        
        return {
            'date': date,
            'total_entries': len(daily_data),
            'avg_focus_score': np.mean(focus_scores),
            'min_focus_score': np.min(focus_scores),
            'max_focus_score': np.max(focus_scores),
            'avg_fatigue_score': np.mean(fatigue_scores),
            'avg_distraction_score': np.mean(distraction_scores),
            'app_categories': dict(app_categories)
        }


class HeatmapGenerator:
    def __init__(self, log_path=None):
        self.log_path = log_path
    
    def generate_heatmap(self, output_path=None, date=None):
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available. Cannot generate heatmap.")
            return None
        
        if output_path is None:
            output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'focus_heatmap.png')
        
        if self.log_path is None or not os.path.exists(self.log_path):
            print("No log file found.")
            return None
        
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        
        hourly_data = defaultdict(list)
        
        with open(self.log_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['date'] == date:
                    try:
                        time_str = row['time']
                        hour = int(time_str.split(':')[0])
                        focus_score = float(row['focus_score'])
                        hourly_data[hour].append(focus_score)
                    except:
                        continue
        
        if not hourly_data:
            print(f"No data found for {date}")
            return None
        
        hours = sorted(hourly_data.keys())
        avg_scores = [np.mean(hourly_data[h]) for h in hours]
        
        fig, ax = plt.subplots(figsize=(12, 4))
        
        cmap = LinearSegmentedColormap.from_list(
            'focus_cmap',
            ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff'],
            N=256
        )
        
        scores_array = np.array(avg_scores).reshape(1, -1)
        im = ax.imshow(scores_array, aspect='auto', cmap=cmap, 
                       extent=[hours[0]-0.5, hours[-1]+0.5, 0, 1],
                       vmin=0, vmax=1)
        
        ax.set_yticks([])
        ax.set_xticks(hours)
        ax.set_xticklabels([f'{h}:00' for h in hours], rotation=45)
        ax.set_xlabel('Hour of Day')
        ax.set_title(f'Focus Score Heatmap - {date}', fontsize=14, pad=20)
        
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.15)
        cbar.set_label('Focus Score (0 = Distracted, 1 = Focused)')
        cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cbar.set_ticklabels(['Low', 'Below Avg', 'Average', 'Good', 'High'])
        
        for i, (hour, score) in enumerate(zip(hours, avg_scores)):
            ax.text(hour, 0.5, f'{score:.2f}', 
                   ha='center', va='center',
                   color='white' if score < 0.5 else 'black',
                   fontweight='bold')
        
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def generate_daily_report(self, output_path=None, date=None):
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available. Cannot generate report.")
            return None
        
        if self.log_path is None or not os.path.exists(self.log_path):
            print("No log file found.")
            return None
        
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        
        hourly_data = defaultdict(lambda: {'focus': [], 'fatigue': [], 'distraction': []})
        
        with open(self.log_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['date'] == date:
                    try:
                        time_str = row['time']
                        hour = int(time_str.split(':')[0])
                        hourly_data[hour]['focus'].append(float(row['focus_score']))
                        hourly_data[hour]['fatigue'].append(float(row['fatigue_score']))
                        hourly_data[hour]['distraction'].append(float(row['distraction_score']))
                    except:
                        continue
        
        if not hourly_data:
            print(f"No data found for {date}")
            return None
        
        hours = sorted(hourly_data.keys())
        avg_focus = [np.mean(hourly_data[h]['focus']) for h in hours]
        avg_fatigue = [np.mean(hourly_data[h]['fatigue']) for h in hours]
        avg_distraction = [np.mean(hourly_data[h]['distraction']) for h in hours]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        ax1.plot(hours, avg_focus, 'o-', color='#4d96ff', linewidth=2, label='Focus Score')
        ax1.fill_between(hours, avg_focus, alpha=0.3, color='#4d96ff')
        ax1.set_ylabel('Score')
        ax1.set_title(f'Daily Focus Trend - {date}', fontsize=14, pad=15)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        ax1.set_xticks(hours)
        ax1.set_xticklabels([f'{h}:00' for h in hours], rotation=45)
        
        ax2.plot(hours, avg_fatigue, 'o-', color='#ff6b6b', linewidth=2, label='Fatigue Score')
        ax2.plot(hours, avg_distraction, 'o-', color='#ffd93d', linewidth=2, label='Distraction Score')
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Score')
        ax2.set_title('Fatigue and Distraction Trends', fontsize=14, pad=15)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)
        ax2.set_xticks(hours)
        ax2.set_xticklabels([f'{h}:00' for h in hours], rotation=45)
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'daily_report.png')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
