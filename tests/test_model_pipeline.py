import unittest

import torch
from PIL import Image

from src.data.transforms import build_transforms
from src.models.cnn import WasteCNN


class ModelPipelineTests(unittest.TestCase):
    def test_evaluation_transform_returns_normalized_image_tensor(self) -> None:
        _, evaluation_transform = build_transforms(image_size=64)
        image = Image.new("RGB", (180, 120), color=(128, 128, 128))

        tensor = evaluation_transform(image)

        self.assertEqual(tuple(tensor.shape), (3, 64, 64))
        self.assertTrue(torch.isfinite(tensor).all())

    def test_training_transform_returns_requested_shape(self) -> None:
        train_transform, _ = build_transforms(image_size=64)
        image = Image.new("RGB", (180, 120), color=(30, 80, 140))

        tensor = train_transform(image)

        self.assertEqual(tuple(tensor.shape), (3, 64, 64))
        self.assertTrue(torch.isfinite(tensor).all())

    def test_cnn_forward_and_backward_for_variable_image_sizes(self) -> None:
        model = WasteCNN()
        for image_size in (64, 224):
            images = torch.randn(2, 3, image_size, image_size)
            logits = model(images)

            self.assertEqual(tuple(logits.shape), (2, 6))
            self.assertTrue(torch.isfinite(logits).all())
            loss = logits.square().mean()
            loss.backward()

        self.assertIsNotNone(model.classifier.weight.grad)
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_transforms(image_size=16)
        with self.assertRaises(ValueError):
            WasteCNN(num_classes=1)


if __name__ == "__main__":
    unittest.main()
