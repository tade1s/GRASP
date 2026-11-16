"""Retain valid positive-area subpixel GT, without changing the vendor dataset."""
from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS


@DATASETS.register_module()
class PositiveBoxCocoDataset(CocoDataset):
    """Native COCO parsing except the storage-space one-pixel size cutoff.

    Floating-point COCO boxes are not enlarged. Crop/resize filtering later in
    the unchanged native pipeline remains active. Validation uses CocoDataset.
    """

    def parse_data_info(self, raw_data_info):
        info = super().parse_data_info(dict(raw_data_info, raw_ann_info=[]))
        image = raw_data_info['raw_img_info']
        instances = []
        for ann in raw_data_info['raw_ann_info']:
            if ann.get('ignore', False):
                continue
            x, y, w, h = ann['bbox']
            inter_w = max(0, min(x + w, image['width']) - max(x, 0))
            inter_h = max(0, min(y + h, image['height']) - max(y, 0))
            if inter_w * inter_h == 0 or ann['area'] <= 0 or w <= 0 or h <= 0:
                continue
            if ann['category_id'] not in self.cat_ids:
                continue
            instance = dict(ignore_flag=int(bool(ann.get('iscrowd', False))),
                            bbox=[x, y, x + w, y + h],
                            bbox_label=self.cat2label[ann['category_id']])
            if ann.get('segmentation', None):
                instance['mask'] = ann['segmentation']
            instances.append(instance)
        info['instances'] = instances
        return info
