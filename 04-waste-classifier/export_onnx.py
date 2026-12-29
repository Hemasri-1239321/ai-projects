"""Turns best_model.pth (saved by the notebook) into waste_model.onnx for the demo.

Run it next to best_model.pth:  pip install torch torchvision onnx onnxscript && python export_onnx.py
"""
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from torchvision.models import resnet18

saved = torch.load("best_model.pth", map_location="cpu")
net = resnet18()
net.fc = nn.Linear(512, len(saved["classes"]))
net.load_state_dict(saved["weights"])


class WithHeatmaps(nn.Module):
    """Returns the scores and one 7 x 7 heatmap per class.

    ResNet averages its last 7 x 7 feature map and gives it to one linear layer. Using that layer
    on every spot instead of on the average shows how much each spot added to the score. For this
    network that is the same as Grad-CAM, so the demo doesn't need gradients.
    """

    def __init__(self, net):
        super().__init__()
        self.features = nn.Sequential(*list(net.children())[:-2])   # everything before the average pooling
        self.fc = net.fc

    def forward(self, image):
        f = self.features(image)
        scores = self.fc(f.mean((2, 3)))
        heatmaps = nn.functional.conv2d(f, self.fc.weight[:, :, None, None])
        return scores, heatmaps


torch.onnx.export(
    WithHeatmaps(net).eval(), (torch.zeros(1, 3, 224, 224),), "waste_model.onnx",
    input_names=["image"], output_names=["scores", "heatmaps"], external_data=False,
)

# Store the convolution weights as 16-bit numbers: 45 MB -> 22 MB.
# On the 384 test photos it still gets 88% (337 right, the notebook had 338)
model = onnx.load("waste_model.onnx")
for w in model.graph.initializer:
    values = numpy_helper.to_array(w)
    if values.ndim == 4:
        name = w.name
        w.CopyFrom(numpy_helper.from_array(values.astype("float16"), name + "_16bit"))
        model.graph.node.insert(0, helper.make_node("Cast", [name + "_16bit"], [name], to=TensorProto.FLOAT))
onnx.checker.check_model(model)
onnx.save(model, "waste_model.onnx")
print("saved waste_model.onnx")
