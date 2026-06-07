"""Interface to PIE dataset annotations."""
from pathlib import Path
from typing import Any
import sys

class PIEInterface:
    """
    Wraps official PIE data interface to extract:
    - Bounding box sequences per pedestrian
    - Ego-vehicle speed per frame
    - Crossing intention labels
    - Action labels (walking, standing, looking)
    - Context labels (crosswalk, traffic_light, intersection)
    """
    
    def __init__(self, data_root: str = "data/PIE_dataset"):
        self.data_root = Path(data_root)
        self.import_path = self.data_root
        self.data_path = self.data_root

        if self.data_root.name != "repo" and (self.data_root / "repo").exists():
            self.import_path = self.data_root / "repo"

        if str(self.import_path) not in sys.path:
            sys.path.insert(0, str(self.import_path))
        if (self.import_path / "utilities").exists() and str(self.import_path / "utilities") not in sys.path:
            sys.path.insert(0, str(self.import_path / "utilities"))

        if not (self.data_root / "annotations").exists() and (self.import_path / "annotations").exists():
            self.data_path = self.import_path

        try:
            from pie_data import PIE  # type: ignore
            self.pie = PIE(data_path=str(self.data_path))
        except Exception:
            self.pie = None

    @staticmethod
    def _format_action(action_label: int, look_label: int) -> str:
        action = "walking" if action_label == 1 else "standing"
        if look_label == 1:
            return f"{action}_looking"
        return action

    @staticmethod
    def _get_speed_for_frame(veh_annotations: dict[int, dict[str, float]], frame_id: int) -> float:
        if frame_id in veh_annotations:
            frame_data = veh_annotations[frame_id]
            for key in ["OBD_speed", "GPS_speed", "speed"]:
                if key in frame_data:
                    return float(frame_data[key])
        return 0.0

    @staticmethod
    def _get_traffic_light_context(traffic_annotations: dict[str, Any]) -> int:
        traffic_states = []
        for ann in traffic_annotations.values():
            if ann.get("obj_class") != "traffic_light":
                continue
            states = ann.get("state", [])
            traffic_states.extend(states)
        if any(int(s) == 3 for s in traffic_states):
            return 2
        if any(int(s) == 1 for s in traffic_states):
            return 1
        return 0

    @staticmethod
    def _get_crosswalk_context(traffic_annotations: dict[str, Any], frame_ids: list[int]) -> int:
        for ann in traffic_annotations.values():
            if ann.get("obj_class") != "crosswalk":
                continue
            if any(f in ann.get("frames", []) for f in frame_ids):
                return 1
        return 0

    def get_pedestrian_data(self, split: str = "train") -> list[dict[str, Any]]:
        """
        Extract all pedestrian samples for a given split.

        Args:
            split: 'train', 'val', or 'test'

        Returns:
            List of dicts, each containing the keys expected by the pipeline.
        """
        if self.pie is None:
            raise RuntimeError("PIE wrapper not available. Ensure the PIE repo is present in data_root.")

        split = split.lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        database = self.pie.generate_database()
        set_ids = self.pie._get_image_set_ids(split)
        samples = []
        for set_id in set_ids:
            if set_id not in database:
                continue
            for vid, vid_data in database[set_id].items():
                ped_annotations = vid_data.get("ped_annotations", {})
                traffic_annotations = vid_data.get("traffic_annotations", {})
                vehicle_annotations = vid_data.get("vehicle_annotations", {})
                traffic_light = self._get_traffic_light_context(traffic_annotations)
                for ped_id, ped_data in ped_annotations.items():
                    frames = list(ped_data.get("frames", []))
                    bboxes = [list(map(float, bb)) for bb in ped_data.get("bbox", [])]
                    actions = [self._format_action(a, l)
                               for a, l in zip(ped_data.get("behavior", {}).get("action", []),
                                               ped_data.get("behavior", {}).get("look", []))]
                    crosses = [int(max(0, c)) for c in ped_data.get("behavior", {}).get("cross", [])]
                    attrs = ped_data.get("attributes", {})
                    speeds = [self._get_speed_for_frame(vehicle_annotations, f) for f in frames]

                    sample = {
                        "ped_id": f"{set_id}_{vid}_{ped_id}",
                        "video_id": vid,
                        "frames": frames,
                        "bbox": bboxes,
                        "action": actions,
                        "cross": crosses,
                        "intention_prob": float(attrs.get("intention_prob", float(any(c == 1 for c in crosses)))),
                        "crossing_point": int(attrs.get("crossing_point", -1)),
                        "ego_speed": speeds,
                        "traffic_light": int(attrs.get("signalized", 0)),
                        "crosswalk": self._get_crosswalk_context(traffic_annotations, frames),
                        "intersection": int(attrs.get("intersection", 0) > 0),
                        "num_lanes": int(attrs.get("num_lanes", 2)),
                        "time_of_day": str(attrs.get("time_of_day", "day")),
                    }
                    samples.append(sample)
        return samples

    def get_splits(self) -> dict[str, list[str]]:
        if self.pie is None:
            raise RuntimeError("PIE wrapper not available")
        splits = {}
        for split in ["train", "val", "test"]:
            samples = self.get_pedestrian_data(split=split)
            splits[split] = [s["ped_id"] for s in samples]
        return splits
