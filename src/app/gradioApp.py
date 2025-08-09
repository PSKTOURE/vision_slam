import gradio as gr
from src.depth.depth import Depth
from src.utils import get_abs_path

class GradioApp:
    """Gradio app for 3D reconstruction."""
    def __init__(self):
        self.depth = Depth(encoder="vits")
        self.iface = gr.Interface(
            self.generate_mesh,
            inputs=gr.Image(),
            outputs=[
                gr.Model3D(label="mesh", clear_color=[1.0, 1.0, 1.0, 1.0]),
                gr.Image(label="depth map"),
            ],
            title="3D Reconstruction",
            flagging_options=None,
            examples=[
                [get_abs_path("images/misc/board3.jpg")],
            ],
        )


    def generate_mesh(self, image):
        print(image.shape)
        return self.depth.save_point_cloud(raw_image=image)


if __name__ == "__main__":
    app = GradioApp()
    app.iface.launch()
