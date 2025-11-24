function toggleHiddenBar() {
    const hiddenBar = document.getElementById('hiddenBar');
    const toggleButton = document.getElementById('toggleButton');
    hiddenBar.classList.toggle('open');
    toggleButton.classList.toggle('open');
}

async function getSessionAndEvaluationID() {
    const BASE_URL = "https://api.siu.edu.vn/siu_chillout_1";
    const USERNAME = "siu_chillout";
    const PASSWORD = "siu_chillout";

    try {
        const loginResp = await fetch(`${BASE_URL}/api/v2/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: USERNAME,
                password: PASSWORD
            })
        });

        if (!loginResp.ok) {
            throw new Error(`Login failed: ${loginResp.status}`);
        }

        const loginData = await loginResp.json();
        const sessionID = loginData.sessionId;
        console.log("✅ Logged in, session ID:", sessionID);

        // Step 2: Get evaluations
        const evalResp = await fetch(`${BASE_URL}/api/v2/client/evaluation/list?session=${sessionID}`);
        if (!evalResp.ok) {
            throw new Error(`Failed to fetch evaluations: ${evalResp.status}`);
        }

        const evaluations = await evalResp.json();
        const activeEval = evaluations.find(e => e.status === "ACTIVE");

        if (!activeEval) {
            throw new Error("❌ No active evaluation found.");
        }

        const evaluationID = activeEval.id;
        console.log("📌 Active Evaluation ID:", evaluationID);

        // Set values in the inputs
        document.getElementById('sessionIDInput').value = sessionID;
        document.getElementById('evaluationIDInput').value = evaluationID;

        // Save to localStorage
        localStorage.setItem('lastSessionID', sessionID);
        localStorage.setItem('lastEvaluationID', evaluationID);

    } catch (err) {
        console.error(err);
        alert("Error fetching Session/Evaluation ID: " + err.message);
    }
}

function submitAPI(submissionType) {
    const sessionID = document.getElementById("sessionIDInput").value;
    const evaluationID = document.getElementById("evaluationIDInput").value;
    const videoName = document.getElementById("videoNameInput").value;
    const frame = document.getElementById("frameInput").value;
    const qaAnswer = document.getElementById("qaAnswer").value;

    if (!sessionID || !evaluationID) {
        alert('Session ID and Evaluation ID required.');
        return;
    }

    let requestBody = {};
    if (submissionType === "QA") {
        requestBody = {
            session: sessionID,
            answerSets: [{
                answers: [{ text: `${qaAnswer}-${videoName}-${frame}` }]
            }]
        };
    } else if (submissionType === "KIS") {
        requestBody = {
            session: sessionID,
            answerSets: [{
                answers: [{
                    mediaItemName: videoName,
                    start: frame,
                    end: frame
                }]
            }]
        };
    }

    fetch(`https://api.siu.edu.vn/siu_chillout_1/api/v2/submit/${evaluationID}?session=${sessionID}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody)
    })
    .then(res => res.json())
    .then(data => {
        const output = data?.submission ?? "No 'submission' key in response.";
        document.getElementById("statusBox").value = output;
        localStorage.setItem('lastSessionID', sessionID);
        localStorage.setItem('lastEvaluationID', evaluationID);
    })
    .catch(err => {
        document.getElementById("statusBox").value = "Error: " + err.message;
    });
}

function updateSelectedFramesList() {
    const container = document.getElementById('selectedFramesList');
    container.innerHTML = '';

    selectedFramesTRAKE.forEach((frame, index) => {
        const item = document.createElement('div');
        item.className = "frame-item";
        item.innerHTML = `
            <span>${index + 1}. ${frame.videoName}, ${frame.frameId}</span>
            <button onclick="moveFrame(${index}, -1)">▲</button>
            <button onclick="moveFrame(${index}, 1)">▼</button>
            <button onclick="removeFrame(${index})">✖</button>
        `;
        container.appendChild(item);
    });
}

function moveFrame(index, direction) {
    const newIndex = index + direction;
    if (newIndex < 0 || newIndex >= selectedFramesTRAKE.length) return; // out of bounds
    [selectedFramesTRAKE[index], selectedFramesTRAKE[newIndex]] =
        [selectedFramesTRAKE[newIndex], selectedFramesTRAKE[index]];
    updateSelectedFramesList();
}

function removeFrame(index) {
    selectedFramesTRAKE.splice(index, 1);
    updateSelectedFramesList();
}
        
document.addEventListener('DOMContentLoaded', function () {
    const queryBox = document.getElementById('query_table');
    const lastQuery = localStorage.getItem('queryText');
    if (lastQuery) {
        queryBox.value = lastQuery;
    }
    queryBox.addEventListener('input', function() {
        localStorage.setItem('queryText', queryBox.value);
    });
    
    getSessionAndEvaluationID();

    const images = document.querySelectorAll('.big-img');
    images.forEach(img => {
        img.style.width = "234px";  
        img.style.height = "auto";  
    });

    const slider = document.getElementById('imageSizeSlider');
    const output = document.getElementById('sliderValue');

    slider.oninput = function () {
        const w = this.value;
        const h = w / 2;
        output.textContent = w + 'px';
        images.forEach(img => {
            img.style.width = w + 'px';
            img.style.height = h + 'px';
        });
    };

    const lastSession = localStorage.getItem('lastSessionID');
    const lastEval = localStorage.getItem('lastEvaluationID');
    if (lastSession) document.getElementById('sessionIDInput').value = lastSession;
    if (lastEval) document.getElementById('evaluationIDInput').value = lastEval;

    document.getElementById('searchForm')?.addEventListener('submit', () => {
        localStorage.setItem('queryText', queryBox.value);
        
    });
});

document.addEventListener('keydown', function (e) {
    const q = document.getElementById('query_table');

    if (e.ctrlKey && e.key === 'x') {
        e.preventDefault();
        q.focus();
    }

    const keyMap = {
        '1': 'MetaCLIP',
        '2': 'DFN5B',
        '3': 'EvaCLIP',
        '4': 'Combine',
    };

    if (e.ctrlKey && keyMap[e.key]) {
        e.preventDefault();
        document.getElementById(keyMap[e.key]).click();
        document.getElementById('submit').click();
    }
});

function extractVideoAndFrame(imgSrc) {
    const parts = imgSrc.split('/');
    const videoName = parts[parts.length - 2];
    const frameIdxRaw = parts[parts.length - 1].replace('.jpg', '');
    const frameIdx = parseInt(frameIdxRaw, 10); 
}

document.getElementById('downloadTrakeBtn').addEventListener('click', () => {
    if (selectedFramesTRAKE.length === 0) {
        alert('No frames selected!');
        return;
    }

    const grouped = {};
    selectedFramesTRAKE.forEach(f => {
        if (!grouped[f.videoName]) grouped[f.videoName] = [];
        grouped[f.videoName].push(f.frameId);
    });

    for (const v in grouped) {
        grouped[v].sort((a, b) => a - b);
    }

    const rows = Object.entries(grouped).map(([video, frames]) => {
        return `${video}, ${frames.join(", ")}`;
    });

    const csvContent = "data:text/csv;charset=utf-8," + rows.join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", "trake_selected_frames.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
});

function downloadCSV() {
    const images = document.querySelectorAll('.big-img');
    const format = document.getElementById('csvFormatSelect').value;
    const answerInput = document.getElementById('qaAnswer').value.trim();
    const rows = [];
    let count = 0;

    images.forEach(img => {
        if (count >= 200) return;

        const { videoName, frameIdx } = extractVideoAndFrame(img.src);

        if (format === "KIS") {
            rows.push(`${videoName}, ${frameIdx}`);
        } 
        else if (format === "QA") {
            const answer = answerInput || "Your Answer";
            rows.push(`${videoName}, ${frameIdx}, "${answer}"`);
        } 
        else if (format === "TRAKE") {
            rows.push(`${videoName}, ${frameIdx}, ${parseInt(frameIdx)+500}, ${parseInt(frameIdx)+1000}`);
        }

        count++;
    });

    const csvContent = "data:text/csv;charset=utf-8," + rows.join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `submission_${format.toLowerCase()}.csv`);
    document.body.appendChild(link);
    link.click();

    document.body.removeChild(link);
}

let selectedFramesTRAKE = [];

document.getElementById('selectFrameBtn').addEventListener('click', () => {
    const videoPlayer = document.getElementById('videoPlayer');
    const videoName = document.getElementById('videoNameInput').value;

    const frameId = Math.round(videoPlayer.currentTime * 1000); // if frame ID = ms
    selectedFramesTRAKE.push({videoName, frameId});

    alert(`Frame selected: ${videoName}, ${frameId}`);
    updateSelectedFramesList(); 
});

document.querySelectorAll('.big-img').forEach(img => {
    img.addEventListener('click', function (event) {
        const imgIdParts = img.id.split(',');
        const timeString = imgIdParts[0];
        const videoName = imgIdParts[2];

        document.getElementById('videoNameInput').value = videoName;

        const timeParts = timeString.split(':').map(Number);
        let timeMs = 0;
        if (timeParts.length === 3) {
            timeMs = (timeParts[0] * 3600 + timeParts[1] * 60 + timeParts[2]) * 1000;
        } else if (timeParts.length === 2) {
            timeMs = (timeParts[0] * 60 + timeParts[1]) * 1000;
        }
        document.getElementById('frameInput').value = timeMs;

        if (event.altKey && event.button === 0) {
            event.preventDefault();

            const folderPrefix = parseInt(videoName.substring(1, 3)) >= 13 ? "1" : "0";
            const path = `/siu_chillout_10/img/dataset/AIC_2025/original_dataset/0/videos/Videos_${videoName.substring(0, 3)}/video/${videoName}.mp4`;

            const videoPlayer = document.getElementById('videoPlayer');
            const videoSource = document.getElementById('videoSource');1
            const modalTitle = document.getElementById('videoModalLabel');

            videoSource.src = path;
            videoPlayer.load();

            modalTitle.textContent = `${videoName} ${timeString}`;

            videoPlayer.addEventListener('loadedmetadata', function () {
                videoPlayer.currentTime = timeMs / 1000;
                videoPlayer.play();
            }, { once: true });

            const videoModalElement = document.getElementById('videoModal');
            const videoModalInstance = new bootstrap.Modal(videoModalElement);
            videoModalInstance.show();

            const playbackSpeedSelect = document.getElementById('playbackSpeedSelect');
            playbackSpeedSelect.value = "2";
            videoPlayer.playbackRate = 2;
        }
    })
});
