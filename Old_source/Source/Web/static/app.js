// Get session and evaluation IDs dynamically
function getSessionID() {
    return document.getElementById("sessionIDInput").value;
}

function getEvaluationIDValue() {
    return document.getElementById("evaluationIDInput").value;
}

// Apply IDs on load
document.addEventListener("DOMContentLoaded", () => {
    restoreQuery();
    applySliderToImages();
    trackHoveredImages();

    document.getElementById('searchForm')?.addEventListener('submit', persistQuery);

    const playbackSpeedSelect = document.getElementById('playbackSpeedSelect');
    const videoPlayer = document.getElementById('videoPlayer');
    const videoModalElement = document.getElementById('videoModal');

    playbackSpeedSelect?.addEventListener('change', () => {
        videoPlayer.playbackRate = parseFloat(playbackSpeedSelect.value);
    });

    videoModalElement?.addEventListener('show.bs.modal', () => {
        playbackSpeedSelect.value = "2";
        videoPlayer.playbackRate = 2;
    });

    videoModalElement?.addEventListener('hide.bs.modal', () => {
        videoPlayer.pause();
        videoPlayer.currentTime = 0;
        videoPlayer.playbackRate = 1;
    });

    document.addEventListener('keydown', handleShortcuts);
});

function toggleHiddenBar() {
    const hiddenBar = document.getElementById('hiddenBar');
    hiddenBar?.classList.toggle('open');
}

function getTeamID() {
    const account = document.getElementById('accountInput').value;
    const password = document.getElementById('passwordInput').value;
    if (!account || !password) return alert('Please provide account and password.');

    fetch('https://eventretrieval.one/api/v2/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: account, password: password })
    })
    .then(res => res.json())
    .then(data => document.getElementById('teamIDInput').value = data["sessionId"])
    .catch(err => console.error('Error:', err));
}

function getEvaluationID() {
    const account = document.getElementById('accountInput').value;
    const password = document.getElementById('passwordInput').value;
    const teamID = document.getElementById('teamIDInput').value;
    if (!account || !password || !teamID) return alert('Please provide all required information.');

    const url = `http://localhost:8909/api/v2/client/evaluation/list?teamid=${teamID}`;

    fetch(url, {
        method: 'GET',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': 'Basic ' + btoa(`${account}:${password}`)
        }
    })
    .then(res => res.json())
    .then(data => console.log('Evaluation IDs:', data.map(e => e.id)))
    .catch(err => console.error('Error:', err));
}

function applySliderToImages() {
    const slider = document.getElementById('imageSizeSlider');
    const output = document.getElementById('sliderValue');
    const images = document.querySelectorAll('.big-img');

    if (slider && output) {
        slider.oninput = function () {
            const w = this.value;
            const h = w / 2;
            output.textContent = `${w}px`;
            images.forEach(img => {
                img.style.width = `${w}px`;
                img.style.height = `${h}px`;
            });
        };
    }
}

function persistQuery() {
    const queryInput = document.getElementById('query_table').value;
    localStorage.setItem('queryText', queryInput);
}

function restoreQuery() {
    const savedQuery = localStorage.getItem('queryText');
    if (savedQuery) document.getElementById('query_table').value = savedQuery;
}

function submitAPI(submissionType) {
    const sessionID = getSessionID();
    const evaluationID = getEvaluationIDValue();
    const videoName = document.getElementById("videoNameInput").value;
    const frame = document.getElementById("frameInput").value;
    const qaAnswer = document.getElementById("qaAnswer").value;

    if (!sessionID || !evaluationID) return alert('Session ID or Evaluation ID missing.');

    let requestBody = {
        session: sessionID,
        answerSets: [{ answers: [] }]
    };

    if (submissionType === "QA") {
        requestBody.answerSets[0].answers.push({ text: `${qaAnswer}-${videoName}-${frame}` });
    } else if (submissionType === "KIS") {
        requestBody.answerSets[0].answers.push({ mediaItemName: videoName, start: frame, end: frame });
    }

    fetch(`http://localhost:8909/api/v2/submit/${evaluationID}?session=${sessionID}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody)
    })
    .then(res => res.headers.get('content-type')?.includes('application/json') ? res.json() : res.text())
    .then(data => {
        const box = document.getElementById("statusBox");
        box.value = typeof data === 'object' ? JSON.stringify(data) : data;
    })
    .catch(error => document.getElementById("statusBox").value = "Error: " + error.message);
}

function handleShortcuts(event) {
    const queryInput = document.getElementById('query_table');
    const transCheckbox = document.getElementById('trans');
    const hoverImgPath = hoverImagePath;

    if (event.ctrlKey) {
        switch (event.key) {
            case '5':
                event.preventDefault();
                if (hoverImgPath) {
                    queryInput.value = hoverImgPath;
                    document.getElementById('summary').value = 1;
                    document.getElementById('Laion').click();
                    document.getElementById('submit').click();
                }
                break;
            case 'k':
                event.preventDefault();
                queryInput.focus();
                break;
            case '1':
            case '2':
            case '3':
            case '4':
                event.preventDefault();
                document.getElementById(['Laion','DFN5B','Combine','SigLIP'][parseInt(event.key)-1]).click();
                document.getElementById('submit').click();
                break;
            case 'm':
                event.preventDefault();
                if (transCheckbox) transCheckbox.checked = !transCheckbox.checked;
                break;
        }
    }
}

let hoverImagePath = "";
function trackHoveredImages() {
    document.querySelectorAll('.big-img').forEach(img => {
        img.addEventListener('mouseenter', () => hoverImagePath = img.src);

        img.addEventListener('click', (event) => {
            const imgId = img.id.split(',');
            const videoName = imgId[2];
            document.getElementById('videoNameInput').value = videoName;

            let timeParts = imgId[0].split(":").map(Number);
            let timeInMs = timeParts.length === 2 ? timeParts[0] * 60 * 1000 + timeParts[1] * 1000 : 0;
            document.getElementById('frameInput').value = timeInMs;

            if (event.altKey && event.button === 0) {
                const timeInSec = timeParts.reduce((acc, val, idx) => acc + val * [3600, 60, 1][3 - timeParts.length + idx], 0);
                const subfolder = videoName.substring(0, 3);
                const path = `/img/dataset/KLTN/0/frames/autoshot/Keyframe_${subfolder}/keyframes/${videoName}/image.jpg`;

                const player = document.getElementById('videoPlayer');
                const source = document.getElementById('videoSource');
                source.src = path;
                player.load();

                document.getElementById('videoModalLabel').textContent = `${videoName} ${imgId[0]}`;

                player.addEventListener('loadedmetadata', () => {
                    player.currentTime = timeInSec;
                    player.play();
                }, { once: true });

                new bootstrap.Modal(document.getElementById('videoModal')).show();
            }
        });
    });
}
