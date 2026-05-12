const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const scoreText = document.getElementById("score");
const detailsText = document.getElementById("details");
const goldenText = document.getElementById("golden");
const reportText = document.getElementById("report");

canvas.width = 640;
canvas.height = 480;

//////////////////////////////////////////////////////
// MediaPipe FaceMesh Setup
//////////////////////////////////////////////////////

const faceMesh = new FaceMesh({
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`;
    }
});

faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

faceMesh.onResults(onResults);

//////////////////////////////////////////////////////
// Camera Start
//////////////////////////////////////////////////////

const camera = new Camera(video, {
    onFrame: async () => {
        await faceMesh.send({ image: video });
    },
    width: 640,
    height: 480
});

camera.start();

//////////////////////////////////////////////////////
// Temporal Smoothing
//////////////////////////////////////////////////////

const landmarkHistory = [];
const MAX_HISTORY = 10;

function smoothLandmarks(landmarks) {

    landmarkHistory.push(landmarks);

    if (landmarkHistory.length > MAX_HISTORY)
        landmarkHistory.shift();

    const smoothed = [];

    for (let i = 0; i < landmarks.length; i++) {

        let sumX = 0;
        let sumY = 0;

        landmarkHistory.forEach(frame => {
            sumX += frame[i].x;
            sumY += frame[i].y;
        });

        smoothed.push({
            x: sumX / landmarkHistory.length,
            y: sumY / landmarkHistory.length
        });
    }

    return smoothed;
}

//////////////////////////////////////////////////////
// Face Regions (for professional drawing)
//////////////////////////////////////////////////////

const FACE_REGIONS = {
    leftEye: [33, 160, 158, 133, 153, 144],
    rightEye: [362, 385, 387, 263, 373, 380],
    leftBrow: [70, 63, 105, 66, 107],
    rightBrow: [336, 296, 334, 293, 300],
    jaw: [234, 93, 132, 58, 172, 136, 150, 149, 176,
        148, 152, 377, 400, 378, 379, 365, 397,
        288, 361, 454],
    cheek: [50, 101, 205, 187, 147, 213, 280, 330, 425, 411]
};

//////////////////////////////////////////////////////
// Drawing Helpers
//////////////////////////////////////////////////////

function drawRegion(points, indexes, color) {

    ctx.beginPath();

    indexes.forEach((i, idx) => {

        const p = points[i];

        if (idx === 0)
            ctx.moveTo(p.x, p.y);
        else
            ctx.lineTo(p.x, p.y);

    });

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
}

function drawMidline(midX) {

    ctx.beginPath();
    ctx.moveTo(midX, 0);
    ctx.lineTo(midX, canvas.height);

    ctx.strokeStyle = "red";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "white";
    ctx.font = "18px Arial";
    ctx.fillText("Midline", midX + 10, 30);
}

//////////////////////////////////////////////////////
// Main Processing
//////////////////////////////////////////////////////

function onResults(results) {

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);

    if (!results.multiFaceLandmarks.length) return;

    const landmarks = results.multiFaceLandmarks[0];

    const smoothed = smoothLandmarks(landmarks);

    analyzeFace(smoothed);
}

//////////////////////////////////////////////////////
// Face Analysis Logic
//////////////////////////////////////////////////////

function analyzeFace(landmarks) {

    const points = landmarks.map(p => ({
        x: p.x * canvas.width,
        y: p.y * canvas.height
    }));

    const leftFace = points[234];
    const rightFace = points[454];

    const midX = (leftFace.x + rightFace.x) / 2;

    ///////////////////////////
    // Draw Professional Mesh
    ///////////////////////////

    drawRegion(points, FACE_REGIONS.leftEye, "lime");
    drawRegion(points, FACE_REGIONS.rightEye, "lime");

    drawRegion(points, FACE_REGIONS.leftBrow, "blue");
    drawRegion(points, FACE_REGIONS.rightBrow, "blue");
    drawRegion(points, FACE_REGIONS.cheek, "yellow");
    drawRegion(points, FACE_REGIONS.jaw, "cyan");


    drawMidline(midX);

    ///////////////////////////
    // Symmetry Calculation
    ///////////////////////////

    let leftPoints = [];
    let rightPoints = [];

    points.forEach(pt => {
        if (pt.x < midX) leftPoints.push(pt);
        else rightPoints.push(pt);
    });

    const mirroredLeft = leftPoints.map(pt => ({
        x: 2 * midX - pt.x,
        y: pt.y
    }));

    let distances = [];

    for (let i = 0; i < Math.min(mirroredLeft.length, rightPoints.length); i++) {

        const xm = mirroredLeft[i].x;
        const ym = mirroredLeft[i].y;

        const xr = rightPoints[i].x;
        const yr = rightPoints[i].y;

        const dist = Math.sqrt((xr - xm) ** 2 + (yr - ym) ** 2);

        distances.push(dist);
    }

    const avgDist =
        distances.reduce((a, b) => a + b, 0) / distances.length;

    const symmetryScore =
        Math.max(0, 100 - avgDist).toFixed(0);

    ///////////////////////////
    // Detailed Asymmetry
    ///////////////////////////

    const leftJaw = points[234];
    const rightJaw = points[454];

    const leftCheek = points[50];
    const rightCheek = points[280];

    const jawDiff = Math.abs(leftJaw.y - rightJaw.y);

    const mmScale = 0.26;

    const jawMM = (jawDiff * mmScale).toFixed(1);

    let message = "";

    message += (rightCheek.y > leftCheek.y)
        ? "Right cheek slightly lower<br>"
        : "Left cheek slightly lower<br>";

    message += `Jaw uneven by ${jawMM} mm`;

    ///////////////////////////
    // Golden Ratio
    ///////////////////////////

    const faceHeight = points[152].y - points[10].y;
    const faceWidth = Math.abs(points[234].x - points[454].x);

    const goldenRatio = (faceHeight / faceWidth).toFixed(2);

    let goldenMsg = "";

    if (goldenRatio >= 1.6 && goldenRatio <= 1.62)
        goldenMsg = `Face Golden Ratio ≈ ${goldenRatio} (Ideal)`;
    else if (goldenRatio < 1.6)
        goldenMsg = `Face Golden Ratio ≈ ${goldenRatio} → Slightly wide face`;
    else
        goldenMsg = `Face Golden Ratio ≈ ${goldenRatio} → Slightly long face`;

    ///////////////////////////
    // Face Proportion Report
    ///////////////////////////

    const eyeDistance = Math.abs(points[33].x - points[263].x);

    const eyeRatio = (eyeDistance / faceWidth).toFixed(2);

    const reportMsg =
        `Eye Distance / Face Width: ${eyeRatio} (Proportional)`;

    ///////////////////////////
    // Display Results
    ///////////////////////////

    scoreText.innerHTML = `Symmetry Score: ${symmetryScore}%`;
    detailsText.innerHTML = message;
    goldenText.innerHTML = goldenMsg;
    reportText.innerHTML = reportMsg;
}

//////////////////////////////////////////////////////
// Save PDF
//////////////////////////////////////////////////////

document.getElementById("savePDF").addEventListener("click", async () => {

    const resultsDiv = document.getElementById("results");

    const canvasCapture = await html2canvas(resultsDiv);

    const imgData = canvasCapture.toDataURL('image/png');

    const { jsPDF } = window.jspdf;

    const pdf = new jsPDF('p', 'mm', 'a4');

    pdf.addImage(imgData, 'PNG', 10, 10, 190, 0);

    pdf.save('Face_Proportion_Report.pdf');
});
