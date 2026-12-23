
import torch
from torchvision import transforms, models
import os
import numpy as np
import rospy


class RgbSegmentation:
    def __init__(self):
        self.img_channels = 3
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_path = "/home/scctower1/models/sea_ice_segmentation_model_2.pt"

        self.overlay_opacity = 0.5

        self.object_classes = [[109, 158, 235],
                               [147, 196, 125],
                               [255, 255, 0],
                               [0, 162, 122],
                               [152, 72, 6],
                               [194, 123, 160], 
                               [255, 217, 102], 
                               [204, 0, 0],
                               [17, 85, 204]] 

        self.num_classes = len(self.object_classes)

    def set_opacity(self, value: float):
        overlay_opacity = value

    def get_opacity(self) -> float:
        return self.overlay_opacity

    def load_saved_model(self):
        self.model = models.segmentation.fcn_resnet101(weights=None,
                                                        num_classes=self.num_classes)
        self.model.load_state_dict(torch.load(self.model_path))

        self.model.to(self.device)

    def hot_decode(self, input, image: np.ndarray) -> np.ndarray:

        if __debug__:
            print(f"Image size: {image.size()} and type {image.dtype} and input {input.dtype}")

        height, width = image.size()

        result_image = np.zeros([height, width, self.img_channels], dtype=np.uint8)

        for i in range(height):
            for j in range(width):
                key = image[i, j].item()
                result_image[i, j, :] = self.object_classes[key] 

        for i in range(height):
            for j in range(width):
                result_image[i, j, :] = ((input[i,j, :] * self.overlay_opacity ) + (result_image[i, j, :] * (1 - self.overlay_opacity ))).astype(np.uint8)

        return result_image

    def publish_ros_message(self, img_message, publisher):
        publisher.Publish()

    def predict(self, input_image):

        self.model.to(self.device)

        img_transforms = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406],
                                                             [0.229, 0.224, 0.225])])
        img_to_model = img_transforms(input_image)

        img_to_model = torch.unsqueeze(img_to_model, dim=0)

        img_to_model = img_to_model.to(self.device).float()

        # Set model to evaluation mode
        self.model.eval()

        preds = self.model(img_to_model)
        output_preds = torch.argmax(preds['out'], dim=1)
        output_pred_img = torch.squeeze(output_preds, dim=0)

        segmentation_output = self.hot_decode(input_image, output_pred_img)

        return segmentation_output



