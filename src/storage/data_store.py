import os
import csv
import json
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from ..core import (
    IDataStore,
    FocusRecord,
    FatigueStatus,
    GazeStatus,
    WindowStatus,
    DataStorageError,
    get_logger
)
from ..config import DataLoggingConfig


class CSVDataStore(IDataStore):
    def __init__(self, config: Optional[DataLoggingConfig] = None):
        self._config = config or DataLoggingConfig()
        self._logger = get_logger()
        self._file_path: Optional[str] = None
        self._ensure_file_path()
    
    def _ensure_file_path(self) -> None:
        log_path = self._config.log_path
        if not os.path.isabs(log_path):
            base_dir = Path(__file__).parent.parent.parent
            log_path = str(base_dir / log_path)
        
        self._file_path = log_path
        
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        
        if not os.path.exists(log_path):
            self._create_csv_file()
    
    def _create_csv_file(self) -> None:
        if self._file_path is None:
            return
        
        with open(self._file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'date', 'time',
                'fatigue_score', 'fatigue_level',
                'distraction_score', 'distraction_level',
                'app_category', 'focus_score',
                'gaze_direction', 'total_blinks', 'total_yawns'
            ])
    
    def save_record(self, record: FocusRecord) -> bool:
        if self._file_path is None:
            raise DataStorageError("Data store not initialized", operation="save_record")
        
        try:
            timestamp = record.timestamp
            date_str = timestamp.strftime('%Y-%m-%d')
            time_str = timestamp.strftime('%H:%M:%S')
            
            fatigue_status = record.fatigue_status or FatigueStatus()
            gaze_status = record.gaze_status or GazeStatus()
            window_status = record.window_status or WindowStatus()
            
            row = [
                timestamp.isoformat(),
                date_str,
                time_str,
                f"{fatigue_status.score:.4f}",
                fatigue_status.level.value,
                f"{gaze_status.score:.4f}",
                gaze_status.level.value,
                window_status.current_app_category.value,
                f"{window_status.focus_score:.4f}",
                gaze_status.direction,
                fatigue_status.total_blinks,
                fatigue_status.total_yawns
            ]
            
            with open(self._file_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(row)
            
            return True
            
        except Exception as e:
            raise DataStorageError(
                "Failed to save record",
                operation="save_record",
                original_error=e
            )
    
    def get_records(self, start_time: Optional[datetime] = None,
                     end_time: Optional[datetime] = None,
                     **filters) -> List[FocusRecord]:
        if self._file_path is None:
            return []
        
        records = []
        
        try:
            with open(self._file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                for row in reader:
                    try:
                        timestamp = datetime.fromisoformat(row['timestamp'])
                        
                        if start_time and timestamp < start_time:
                            continue
                        if end_time and timestamp > end_time:
                            continue
                        
                        record = self._row_to_record(row, timestamp)
                        records.append(record)
                    except Exception as e:
                        self._logger.debug(f"Failed to parse row: {e}")
                        continue
            
            return records
            
        except Exception as e:
            raise DataStorageError(
                "Failed to read records",
                operation="get_records",
                original_error=e
            )
    
    def _row_to_record(self, row: Dict[str, str], timestamp: datetime) -> FocusRecord:
        from ..core import FatigueLevel, DistractionLevel, AppCategory
        
        fatigue_status = FatigueStatus(
            score=float(row.get('fatigue_score', 0.0)),
            level=FatigueLevel(row.get('fatigue_level', 'normal')),
            total_blinks=int(row.get('total_blinks', 0)),
            total_yawns=int(row.get('total_yawns', 0))
        )
        
        gaze_status = GazeStatus(
            score=float(row.get('distraction_score', 0.0)),
            level=DistractionLevel(row.get('distraction_level', 'focused')),
            direction=row.get('gaze_direction', 'center')
        )
        
        app_category = AppCategory(row.get('app_category', 'unknown'))
        window_status = WindowStatus(
            current_app_category=app_category,
            focus_score=float(row.get('focus_score', 0.0))
        )
        
        return FocusRecord(
            timestamp=timestamp,
            fatigue_status=fatigue_status,
            gaze_status=gaze_status,
            window_status=window_status,
            overall_focus_score=float(row.get('focus_score', 0.0))
        )
    
    def get_daily_stats(self, date: Optional[datetime] = None) -> Dict[str, Any]:
        if date is None:
            date = datetime.now()
        
        start_time = datetime(date.year, date.month, date.day, 0, 0, 0)
        end_time = datetime(date.year, date.month, date.day, 23, 59, 59)
        
        records = self.get_records(start_time, end_time)
        
        if not records:
            return {}
        
        focus_scores = [r.overall_focus_score for r in records]
        fatigue_scores = [r.fatigue_status.score for r in records if r.fatigue_status]
        distraction_scores = [r.gaze_status.score for r in records if r.gaze_status]
        
        app_categories: Dict[str, int] = defaultdict(int)
        for r in records:
            if r.window_status:
                cat = r.window_status.current_app_category.value
                app_categories[cat] += 1
        
        return {
            'date': date.strftime('%Y-%m-%d'),
            'total_records': len(records),
            'avg_focus_score': sum(focus_scores) / len(focus_scores),
            'min_focus_score': min(focus_scores) if focus_scores else 0,
            'max_focus_score': max(focus_scores) if focus_scores else 0,
            'avg_fatigue_score': sum(fatigue_scores) / len(fatigue_scores) if fatigue_scores else 0,
            'avg_distraction_score': sum(distraction_scores) / len(distraction_scores) if distraction_scores else 0,
            'app_categories': dict(app_categories)
        }
    
    def get_hourly_stats(self, date: Optional[datetime] = None) -> Dict[int, Dict[str, Any]]:
        if date is None:
            date = datetime.now()
        
        start_time = datetime(date.year, date.month, date.day, 0, 0, 0)
        end_time = datetime(date.year, date.month, date.day, 23, 59, 59)
        
        records = self.get_records(start_time, end_time)
        
        hourly_stats: Dict[int, Dict[str, Any]] = defaultdict(lambda: {
            'focus_scores': [],
            'fatigue_scores': [],
            'distraction_scores': [],
            'count': 0
        })
        
        for record in records:
            hour = record.timestamp.hour
            
            hourly_stats[hour]['focus_scores'].append(record.overall_focus_score)
            if record.fatigue_status:
                hourly_stats[hour]['fatigue_scores'].append(record.fatigue_status.score)
            if record.gaze_status:
                hourly_stats[hour]['distraction_scores'].append(record.gaze_status.score)
            hourly_stats[hour]['count'] += 1
        
        result = {}
        for hour, stats in hourly_stats.items():
            result[hour] = {
                'avg_focus': sum(stats['focus_scores']) / len(stats['focus_scores']) if stats['focus_scores'] else 0,
                'avg_fatigue': sum(stats['fatigue_scores']) / len(stats['fatigue_scores']) if stats['fatigue_scores'] else 0,
                'avg_distraction': sum(stats['distraction_scores']) / len(stats['distraction_scores']) if stats['distraction_scores'] else 0,
                'count': stats['count']
            }
        
        return result
    
    def clear_old_records(self, days_to_keep: int = 30) -> int:
        if self._file_path is None:
            return 0
        
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            with open(self._file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            original_count = len(rows)
            kept_rows = []
            deleted_count = 0
            
            for row in rows:
                try:
                    timestamp = datetime.fromisoformat(row['timestamp'])
                    if timestamp >= cutoff_date:
                        kept_rows.append(row)
                    else:
                        deleted_count += 1
                except:
                    kept_rows.append(row)
            
            if deleted_count > 0:
                with open(self._file_path, 'w', newline='', encoding='utf-8') as f:
                    if kept_rows:
                        writer = csv.DictWriter(f, fieldnames=kept_rows[0].keys())
                        writer.writeheader()
                        writer.writerows(kept_rows)
                
                self._logger.info(f"Cleared {deleted_count} old records")
            
            return deleted_count
            
        except Exception as e:
            raise DataStorageError(
                "Failed to clear old records",
                operation="clear_old_records",
                original_error=e
            )


class ReportGenerator:
    def __init__(self, data_store: IDataStore, config: Optional[DataLoggingConfig] = None):
        self._data_store = data_store
        self._config = config or DataLoggingConfig()
        self._logger = get_logger()
    
    def generate_heatmap(self, date: Optional[datetime] = None,
                         output_path: Optional[str] = None) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            self._logger.warning("Matplotlib not available. Cannot generate heatmap.")
            return None
        
        if output_path is None:
            output_path = self._config.heatmap_path
            if not os.path.isabs(output_path):
                base_dir = Path(__file__).parent.parent.parent
                output_path = str(base_dir / output_path)
        
        hourly_stats = self._data_store.get_hourly_stats(date)
        
        if not hourly_stats:
            self._logger.warning("No data found for heatmap generation")
            return None
        
        hours = sorted(hourly_stats.keys())
        avg_scores = [hourly_stats[h]['avg_focus'] for h in hours]
        
        fig, ax = plt.subplots(figsize=(12, 4))
        
        cmap = LinearSegmentedColormap.from_list(
            'focus_cmap',
            ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff'],
            N=256
        )
        
        scores_array = [[s for s in avg_scores]]
        im = ax.imshow(scores_array, aspect='auto', cmap=cmap,
                       extent=[hours[0]-0.5, hours[-1]+0.5, 0, 1],
                       vmin=0, vmax=1)
        
        ax.set_yticks([])
        ax.set_xticks(hours)
        ax.set_xticklabels([f'{h}:00' for h in hours], rotation=45)
        ax.set_xlabel('Hour of Day')
        
        date_str = date.strftime('%Y-%m-%d') if date else 'Today'
        ax.set_title(f'Focus Score Heatmap - {date_str}', fontsize=14, pad=20)
        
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
        
        self._logger.info(f"Heatmap generated: {output_path}")
        return output_path
    
    def generate_daily_report(self, date: Optional[datetime] = None,
                              output_path: Optional[str] = None) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            self._logger.warning("Matplotlib not available. Cannot generate report.")
            return None
        
        if output_path is None:
            output_path = self._config.report_path
            if not os.path.isabs(output_path):
                base_dir = Path(__file__).parent.parent.parent
                output_path = str(base_dir / output_path)
        
        hourly_stats = self._data_store.get_hourly_stats(date)
        
        if not hourly_stats:
            self._logger.warning("No data found for report generation")
            return None
        
        hours = sorted(hourly_stats.keys())
        avg_focus = [hourly_stats[h]['avg_focus'] for h in hours]
        avg_fatigue = [hourly_stats[h]['avg_fatigue'] for h in hours]
        avg_distraction = [hourly_stats[h]['avg_distraction'] for h in hours]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        ax1.plot(hours, avg_focus, 'o-', color='#4d96ff', linewidth=2, label='Focus Score')
        ax1.fill_between(hours, avg_focus, alpha=0.3, color='#4d96ff')
        ax1.set_ylabel('Score')
        
        date_str = date.strftime('%Y-%m-%d') if date else 'Today'
        ax1.set_title(f'Daily Focus Trend - {date_str}', fontsize=14, pad=15)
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
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self._logger.info(f"Daily report generated: {output_path}")
        return output_path


class DataLoggingService:
    def __init__(self, data_store: IDataStore,
                 report_generator: Optional[ReportGenerator] = None,
                 config: Optional[DataLoggingConfig] = None):
        self._data_store = data_store
        self._report_generator = report_generator or ReportGenerator(data_store, config)
        self._config = config or DataLoggingConfig()
        self._logger = get_logger()
        
        self._last_log_time: float = 0
        self._is_running = False
    
    def log(self, fatigue_status: Optional[FatigueStatus] = None,
            gaze_status: Optional[GazeStatus] = None,
            window_status: Optional[WindowStatus] = None,
            force: bool = False) -> bool:
        
        import time
        
        current_time = time.time()
        
        if not force and current_time - self._last_log_time < self._config.log_interval:
            return False
        
        self._last_log_time = current_time
        
        record = FocusRecord(
            timestamp=datetime.now(),
            fatigue_status=fatigue_status,
            gaze_status=gaze_status,
            window_status=window_status,
            overall_focus_score=window_status.focus_score if window_status else 0.0
        )
        
        success = self._data_store.save_record(record)
        
        if success:
            self._logger.debug(f"Record logged: {record.timestamp}")
        
        return success
    
    def generate_heatmap(self, date: Optional[datetime] = None) -> Optional[str]:
        return self._report_generator.generate_heatmap(date)
    
    def generate_daily_report(self, date: Optional[datetime] = None) -> Optional[str]:
        return self._report_generator.generate_daily_report(date)
    
    def get_daily_stats(self, date: Optional[datetime] = None) -> Dict[str, Any]:
        return self._data_store.get_daily_stats(date)
    
    def clear_old_records(self) -> int:
        return self._data_store.clear_old_records(self._config.days_to_keep)
    
    @property
    def log_interval(self) -> float:
        return self._config.log_interval
