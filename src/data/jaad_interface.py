"""Interface to JAAD dataset annotations."""
from pathlib import Path
from typing import Any
import sys
import xml.etree.ElementTree as ET

class JAADInterface:
    """
    Wraps official JAAD data interface.
    Key difference from PIE: no continuous ego-vehicle speed.
    Vehicle motion is categorical: stopped, moving_slow, moving_fast,
    decelerating, accelerating.
    """
    
    def __init__(self, data_root: str = "data/JAAD"):
        self.data_root = Path(data_root)
        self.repo_path = self.data_root
        if self.data_root.name != "repo" and (self.data_root / "repo").exists():
            self.repo_path = self.data_root / "repo"

        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))

        # Prefer the wrapper from repo if available; otherwise fallback to local root.
        try:
            from jaad_data import JAAD  # type: ignore
            self.jaad = JAAD(data_path=str(self.repo_path))
        except Exception:
            self.jaad = None

    @staticmethod
    def _format_action(action_label: int, look_label: int) -> str:
        action = "walking" if action_label == 1 else "standing"
        if look_label == 1:
            return f"{action}_looking"
        return action

    @staticmethod
    def _get_vehicle_motion(vid_root: Path, vid: str, frame_ids: list[int]) -> list[str]:
        vehicle_file = vid_root / "annotations_vehicle" / f"{vid}_vehicle.xml"
        if not vehicle_file.exists():
            return ["moving_slow"] * len(frame_ids)

        tree = ET.parse(vehicle_file)
        root = tree.getroot()
        actions = {int(frame.get("id")): frame.get("action", "moving_slow") for frame in root}
        return [actions.get(fid, "moving_slow") for fid in frame_ids]

    def get_pedestrian_data(self, split: str = "train", subset: str = "beh") -> list[dict[str, Any]]:
        """
        Extract pedestrian samples from JAAD.

        Args:
            split: 'train', 'val', or 'test'
            subset: 'all' or 'beh'

        Returns:
            List of dicts matching the pipeline schema.
        """
        if self.jaad is None:
            raise RuntimeError("JAAD wrapper not available. Ensure the JAAD repo is present in data_root.")

        split = split.lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        subset = subset.lower()
        if subset == "all":
            split_subset = "all_videos"
        elif subset == "default":
            split_subset = "default"
        elif subset == "high_visibility":
            split_subset = "high_visibility"
        elif subset == "beh":
            split_subset = "default"
        else:
            raise ValueError(f"Unsupported subset: {subset}")

        database = self.jaad.generate_database()
        video_ids = self.jaad._get_video_ids_split(split, split_subset)
        samples = []
        for vid in video_ids:
            if vid not in database:
                continue
            vid_data = database[vid]
            ped_annotations = vid_data.get("ped_annotations", {})
            for ped_id, ped_data in ped_annotations.items():
                if subset == "beh" and "b" not in ped_id:
                    continue
                frames = list(ped_data.get("frames", []))
                bboxes = [list(map(float, bb)) for bb in ped_data.get("bbox", [])]
                actions = [self._format_action(a, l)
                           for a, l in zip(ped_data.get("behavior", {}).get("action", []),
                                           ped_data.get("behavior", {}).get("look", []))]
                crosses = [int(max(0, c)) for c in ped_data.get("behavior", {}).get("cross", [])]
                attrs = ped_data.get("attributes", {})
                motion = self._get_vehicle_motion(self.repo_path, vid, frames)

                sample = {
                    "ped_id": f"{vid}_{ped_id}",
                    "video_id": vid,
                    "frames": frames,
                    "bbox": bboxes,
                    "action": actions,
                    "cross": crosses,
                    "intention_prob": float(1.0 if attrs.get("crossing", 0) == 1 else float(any(c == 1 for c in crosses))),
                    "crossing_point": int(attrs.get("crossing_point", attrs.get("decision_point", -1))),
                    "vehicle_motion": motion,
                    "traffic_light": int(attrs.get("signalized", 0)),
                    "crosswalk": int(attrs.get("designated", 0)),
                    "intersection": int(attrs.get("intersection", 0) > 0),
                    "num_lanes": int(attrs.get("num_lanes", 2)),
                    "time_of_day": "day",
                }
                samples.append(sample)
        return samples

    def get_splits(self) -> dict[str, list[str]]:
        if self.jaad is None:
            raise RuntimeError("JAAD wrapper not available")
        splits = {}
        for split in ["train", "val", "test"]:
            samples = self.get_pedestrian_data(split=split, subset="beh")
            splits[split] = [s["ped_id"] for s in samples]
        return splits
