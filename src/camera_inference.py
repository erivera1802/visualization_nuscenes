import onnxruntime as ort
import cv2
import numpy as np

class CameraInference:
    def __init__(self, model_path, threshold):
        self.threshold = threshold

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.ort_sess = ort.InferenceSession(
            model_path,
            providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})],
            sess_options=sess_options
        )

        self.input_resolution = self.ort_sess.get_inputs()[0].shape[2:]

        # Get class names from metadata
        self.class_names = eval(self.ort_sess.get_modelmeta().custom_metadata_map["classes"])

    def predict(self, image_path, intrinsics) -> dict:

        frame = cv2.imread(image_path)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        original_resolution = frame.shape[:2] # HxW
        frame = cv2.resize(frame, self.input_resolution[::-1]) # WxH
        frame = np.expand_dims(frame, axis=0)
        frame = np.transpose(frame, (0, 3, 1, 2)) # NCHW

        inputs = {
            'img' : frame.astype(np.float32),
            'calib' : np.array(intrinsics).reshape(1, 3, 4).astype(np.float32),
            'coord_range' : np.array(
                [[0.0, 0.0], 
                 [original_resolution[1], original_resolution[0]]] # WxH
            ).reshape(1, 2, 2).astype(np.float32),
        }

        cls_id, bbox, dimension, location, ry, score, _ = self.ort_sess.run(None, inputs)
        cls_id, bbox, dimension, location, ry, score = cls_id[0], bbox[0], dimension[0], location[0], ry[0], score[0]

        dets = []
        for i in range(len(score)):
            if score[i] < self.threshold:
                continue
            if True in dimension[i] < 0:
                continue
            dets.append({
                'cls_id': cls_id[i].item(),
                'bbox': bbox[i].tolist(),
                'dimension': dimension[i].tolist(),
                'location': location[i].tolist(),
                'ry': ry[i].item(),
                'score': score[i].item(),
            })
        return dets