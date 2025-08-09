// script.js

const video = document.getElementById("webcamFeed");
const transformedFrame = document.getElementById("transformedFrame");
const fileInput = document.getElementById("imageUpload");
let webcamStream;

function uploadReferenceImage() {
  const file = fileInput.files[0];

  if (!file) {
    console.error("No file selected");
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  fetch("/upload_reference_image", {
    method: "POST",
    body: formData,
  })
    .then((response) => {
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return response.json();
    })
    .then((data) => {
      if (data.success) {
        console.log("Reference image uploaded successfully");
        alert(data.message)
      } else {
        console.error("Error uploading reference image:", data.error);
      }
    })
    .catch((error) => {
      console.error("Error uploading reference image:", error);
    });
}

function startWebcamFeed() {
  navigator.mediaDevices
    .getUserMedia({ video: true })
    .then((stream) => {
      video.srcObject = stream;
      video.style.display = "block";
      webcamStream = stream; // Save the webcam stream
    })
    .catch((error) => {
      console.error("Error accessing webcam:", error);
    });

  setInterval(() => {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const frameDataUrl = canvas.toDataURL("image/jpeg");
    fetch("/transformed_frame_feed", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ frame: frameDataUrl }),
    })
      .then((response) => response.json())
      .then((data) => {
        transformedFrame.src =
          "data:image/jpeg;base64," + data.transformed_frame;
      })
      .catch((error) => {
        console.error("Error fetching transformed frame:", error);
      });
  }, 100); // Request a transformed frame every 100ms = 10fps
}

function stopWebcamFeed() {
  if (webcamStream) {
    const tracks = webcamStream.getTracks();
    tracks.forEach((track) => track.stop());
    video.style.display = "none";
    transformedFrame.src = ""; // Clear the transformed frame
  }
}

function viewPlot() {
  window.location.href = "/3d_plot_page";
}

function openGradio() {
  document.getElementById('gradioFrame').hidden = false;
}