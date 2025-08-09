import base64
import os
import cv2
import numpy as np
import pickle
import open3d as o3d
from io import BytesIO
from PIL import Image
from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from flask import Flask, flash, render_template, request, jsonify
import threading
from src.homography.FramePocessor import FrameProcessor
from src.depth.depth import Depth
from src.app.gradioApp import GradioApp
from src.utils import get_abs_path


plotMap = {
    "templeRing": [
        get_abs_path("bin/sfm_dir/points3D.pkl"),
        get_abs_path("images/misc/im_stack.png"),
        get_abs_path("bin/sfm_dir/meshT.ply"),
    ],
    "vikings": [
        get_abs_path("bin/sfm_dir/points3DV.pkl"),
        get_abs_path("images/misc/im_stackV.jpg"),
        get_abs_path("bin/sfm_dir/meshV.ply"),
    ],
    "templeRing2": [
        get_abs_path("bin/sfm_dir/points3DT_base2.pkl"),
        get_abs_path("images/misc/im_stack_temp2.png"),
        get_abs_path("bin/sfm_dir/meshT_base2.ply"),
    ],
    "vikings2": [
        get_abs_path("bin/sfm_dir/points3DV_base4.pkl"),
        get_abs_path("images/misc/im_stack_vikings2.jpg"),
        get_abs_path("bin/sfm_dir/meshV_base4.ply"),
    ],
}


app = Flask(__name__, static_url_path="/static")

frame_processor = FrameProcessor()
depth = Depth(encoder="vits")

# Gradio app
gradio_app = GradioApp()


# Route for Gradio app
@app.route("/gradio")
def run_gradio():
    return gradio_app.iface.launch(), 200

@app.route('/get_gradio_url', methods=['GET'])
def get_gradio_url():
    gradio_app.iface.launch(share=False)
    return gradio_app.iface.url

# Dash app
dash_app = Dash(__name__, server=app, url_base_pathname="/3d_plot/")

# Callback to update graph based on dropdown value
@dash_app.callback(Output("graph", "figure"), Input("dropdown", "value"))
def update_graph(value):
    points, _, mesh_path = plotMap[value]
    with open(points, "rb") as f:
        x, y, z = pickle.load(f)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    mesh3d = go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=triangles[:, 0],
        j=triangles[:, 1],
        k=triangles[:, 2],
        color="lightpink",
        opacity=0.8,
    )

    # Create a subplot with 1 row and 2 columns
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]]
    )

    # Add the point cloud to the first subplot
    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="markers",
            marker=dict(size=2, color=z, colorscale="Viridis", opacity=0.8),
        ),
        row=1,
        col=1,
    )

    # Add the mesh to the second subplot
    fig.add_trace(mesh3d, row=1, col=2)

    fig.update_layout(width=1600, height=800)
    return fig


# Callback to update image based on dropdown value
@dash_app.callback(Output("image", "src"), Input("dropdown", "value"))
def update_image(value):
    _, img_path, _ = plotMap[value]

    # Load the image
    image = Image.open(img_path)
    # Convert the image to base64
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return f"data:image/jpeg;base64,{img_str}"


# Define the layout
dash_app.layout = html.Div(
    [
        dcc.Dropdown(
            id="dropdown",
            options=[{"label": val, "value": val} for val in plotMap.keys()],
            value="templeRing",
        ),
        dcc.Graph(id="graph"),
        html.Img(id="image"),
    ]
)



@app.route("/3d_plot_page")
def render_page():
    return render_template("3d_plot_page.html")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/cam")
def cam():
    return render_template("cam.html")


# Route for uploading the reference image to the server
@app.route("/upload_reference_image", methods=["POST"])
def upload_reference_image():
    # Check if the 'image' file is in the request
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files["image"]

    # Check if the file has a valid name
    if file.filename == "":
        return jsonify({"success": False, "error": "No selected file"}), 400

    # Save the file to the server
    file_data = file.read()
    frame = cv2.imdecode(np.frombuffer(file_data, np.uint8), cv2.IMREAD_COLOR)
    frame_processor.reference_image = frame
    flash("Reference image uploaded successfully")

    return jsonify({"success": True})


@app.route("/transformed_frame_feed", methods=["POST"])
def transformed_frame_feed():
    # Get the captured frame from the client
    frame_data_url = request.json.get("frame", "")
    frame_data = base64.b64decode(frame_data_url.split(",")[1])
    frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)

    # Process the frame and update the frame processor's state
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame = cv2.equalizeHist(frame)
    frame_processor.transformed_frame = frame_processor.process_frame(frame)

    # Encode the transformed frame as base64
    _, buffer = cv2.imencode(".jpg", frame_processor.transformed_frame)
    transformed_frame_bytes = base64.b64encode(buffer.tobytes()).decode("utf-8")

    # Return the base64-encoded transformed frame as JSON
    return jsonify({"transformed_frame": transformed_frame_bytes})


if __name__ == "__main__":
    threading.Thread(target=run_gradio).start()
    app.run(port=7860)
    # app.run(host="0.0.0.0", port=5000, debug=True)
