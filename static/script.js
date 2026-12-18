// --- DOM Element References ---
const chatHistory = document.getElementById('chat-history');
const userInput = document.getElementById('user-input');
const sendButton = document.getElementById('send-button');
const loadingIndicator = document.getElementById('loading-indicator');
const symptomForm = document.getElementById('symptom-form');
const predictionResultDiv = document.getElementById('prediction-result');
const probabilityPanel = document.getElementById('probability-panel');
const probabilityBars = document.getElementById('probability-bars');
const chatStatusBanner = document.getElementById('chat-status-banner');
const shareContextCheckbox = document.getElementById('share-context-checkbox');
const skipFormButton = document.getElementById('skip-form-button');
const backToAssessmentButton = document.getElementById('back-to-assessment-button');
const clearChatButton = document.getElementById('clear-chat-button');
const downloadSummaryButton = document.getElementById('download-summary-button');
const assessmentFormContainer = document.getElementById('assessment-form-container');
const chatContainer = document.getElementById('chat-container');
const mainContainer = document.getElementById('main-container');

// --- Configuration (API key stays strictly on the Flask backend!) ---
const API_BASE = window.location.protocol === 'file:' ? 'http://127.0.0.1:5000' : '';
const HEALTH_API_URL = `${API_BASE}/health`;
const CHAT_API_URL = `${API_BASE}/api/chat`;
const PREDICTION_API_URL = `${API_BASE}/predict`;

let chatContext = [];
let lastAssessment = null;

// --- Security Helper: Escape HTML before rendering to prevent XSS ---
function escapeHtml(text) {
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatBotResponse(text) {
    let safe = escapeHtml(text);
    safe = safe.replace(/```([\s\S]*?)```/g, (_, code) => {
        const cleaned = code.startsWith('\n') ? code.substring(1) : code;
        return `<pre>${cleaned}</pre>`;
    });
    safe = safe.replace(/`([^`]+)`/g, (_, code) => `<code>${code}</code>`);
    safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    safe = safe.replace(/\n/g, '<br>');
    return safe;
}

function renderProbabilityBars(probabilities) {
    probabilityBars.innerHTML = '';
    if (!Array.isArray(probabilities) || probabilities.length === 0) {
        probabilityPanel.classList.add('hidden');
        return;
    }

    probabilities.forEach((item) => {
        const pct = Math.max(0, Math.min(100, Number(item.percentage) || 0));
        const row = document.createElement('div');
        row.innerHTML = `
            <div class="flex justify-between text-xs text-gray-700 mb-0.5">
                <span>${escapeHtml(item.label)}</span>
                <span class="font-semibold">${pct.toFixed(1)}%</span>
            </div>
            <div class="w-full bg-gray-200 rounded-full h-2">
                <div class="prob-bar-fill h-2 rounded-full" style="width: ${pct}%"></div>
            </div>
        `;
        probabilityBars.appendChild(row);
    });
    probabilityPanel.classList.remove('hidden');
}

function resetChatMessages() {
    chatContext = [];
    chatHistory.innerHTML = '';
    appendMessage(
        "Hello! I'm MindConnect AI. Complete the assessment on the left or click **Skip to Chat** to talk with me anytime.",
        'bot'
    );
}

async function checkServerHealth() {
    try {
        const resp = await fetch(HEALTH_API_URL);
        if (!resp.ok) return;
        const status = await resp.json();
        if (!status.chat_configured) {
            chatStatusBanner.textContent =
                'Chat is in offline mode: set GEMINI_API_KEY in .env on the server to enable live AI replies.';
            chatStatusBanner.classList.remove('hidden');
        } else {
            chatStatusBanner.classList.add('hidden');
        }
    } catch {
        chatStatusBanner.textContent = 'Cannot reach Flask server at http://127.0.0.1:5000. Run `python app.py` first.';
        chatStatusBanner.classList.remove('hidden');
    }
}

// --- UI State Management ---
function enableChatbot() {
    userInput.disabled = false;
    sendButton.disabled = false;
    userInput.focus();

    assessmentFormContainer.classList.add('hidden');
    mainContainer.classList.remove('lg:space-x-6');

    chatContainer.classList.remove('lg:w-2/5');
    chatContainer.classList.add('w-full', 'max-w-4xl', 'mx-auto');

    chatHistory.classList.remove('h-[35vh]', 'min-h-[35vh]');
    chatHistory.classList.add('chat-expanded');

    backToAssessmentButton.classList.remove('hidden');
}

function disableChatbotAndShowForm() {
    userInput.disabled = true;
    sendButton.disabled = true;

    assessmentFormContainer.classList.remove('hidden');
    mainContainer.classList.add('lg:space-x-6');

    chatContainer.classList.remove('w-full', 'max-w-4xl', 'mx-auto');
    chatContainer.classList.add('lg:w-2/5');

    chatHistory.classList.remove('chat-expanded');
    chatHistory.classList.add('h-[35vh]', 'min-h-[35vh]');

    backToAssessmentButton.classList.add('hidden');
    predictionResultDiv.classList.add('hidden');
    probabilityPanel.classList.add('hidden');
    downloadSummaryButton.classList.add('hidden');
    lastAssessment = null;
    resetChatMessages();
}

// --- Chat UI Functions ---
function appendMessage(message, sender) {
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('flex', sender === 'user' ? 'justify-end' : 'justify-start');

    const messageBubble = document.createElement('div');
    messageBubble.classList.add(
        'p-3',
        'rounded-lg',
        'max-w-[85%]',
        'shadow-sm',
        'text-sm',
        sender === 'user' ? 'bg-blue-500' : 'bg-gray-200',
        sender === 'user' ? 'text-white' : 'text-gray-800'
    );
    if (sender === 'bot') {
        messageBubble.classList.add('bot-message');
        messageBubble.innerHTML = formatBotResponse(message);
    } else {
        messageBubble.textContent = message;
    }

    messageDiv.appendChild(messageBubble);
    chatHistory.appendChild(messageDiv);
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

// --- Gemini Chatbot Logic (via backend proxy) ---
async function sendMessage() {
    const prompt = userInput.value.trim();
    if (!prompt || userInput.disabled) return;

    appendMessage(prompt, 'user');
    userInput.value = '';
    loadingIndicator.classList.remove('hidden');
    sendButton.disabled = true;

    try {
        chatContext.push({ role: 'user', parts: [{ text: prompt }] });

        const payload = { contents: chatContext };
        if (lastAssessment && shareContextCheckbox.checked) {
            payload.assessment_context = {
                class_name: lastAssessment.class_name,
                confidence: lastAssessment.confidence,
                top_features: (lastAssessment.top_features || []).map((f) => f.feature),
            };
        }

        const response = await fetch(CHAT_API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        const result = await response.json();
        if (!response.ok) {
            throw new Error(result.error || `API error: ${response.status}`);
        }

        if (result.reply) {
            appendMessage(result.reply, 'bot');
            chatContext.push({ role: 'model', parts: [{ text: result.reply }] });
        } else {
            appendMessage("Sorry, I couldn't get a response right now.", 'bot');
        }
    } catch (error) {
        chatContext.pop();
        console.error('Error sending message:', error);
        appendMessage(`Error: ${error.message}`, 'bot');
    } finally {
        loadingIndicator.classList.add('hidden');
        sendButton.disabled = false;
        userInput.focus();
    }
}

// --- Prediction Logic ---
async function sendPredictionRequest(userInputs) {
    predictionResultDiv.classList.add('hidden');
    predictionResultDiv.classList.remove('bg-green-100', 'text-green-800', 'bg-red-100', 'text-red-800');
    loadingIndicator.classList.remove('hidden');
    const submitBtn = symptomForm.querySelector('button[type="submit"]');
    submitBtn.disabled = true;
    skipFormButton.disabled = true;

    try {
        const response = await fetch(PREDICTION_API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(userInputs),
        });

        const result = await response.json();
        if (!response.ok) {
            throw new Error(result.error || `Prediction API error: ${response.status}`);
        }

        lastAssessment = result;
        renderProbabilityBars(result.probabilities);
        downloadSummaryButton.classList.remove('hidden');

        let message = `**Assessment Summary** (Confidence: ${result.confidence}%)\n${result.prediction}\n\n**Explanation**\n${result.explanation}`;
        if (result.crisis_note && result.crisis_resources) {
            message += `\n\n**Support Resources:** ${result.crisis_resources}`;
        }

        appendMessage(message, 'bot');
        predictionResultDiv.textContent = `Result: ${result.class_name} (${result.confidence}%)`;
        predictionResultDiv.classList.remove('hidden');
        predictionResultDiv.classList.add('bg-green-100', 'text-green-800');
        enableChatbot();
    } catch (error) {
        console.error('Error fetching prediction:', error);
        appendMessage(`Error getting prediction: ${error.message}. Ensure the Flask server is running.`, 'bot');
        predictionResultDiv.textContent = `Prediction Error: ${error.message}`;
        predictionResultDiv.classList.remove('hidden');
        predictionResultDiv.classList.add('bg-red-100', 'text-red-800');
    } finally {
        loadingIndicator.classList.add('hidden');
        submitBtn.disabled = false;
        skipFormButton.disabled = false;
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }
}

function downloadSummary() {
    if (!lastAssessment) return;
    const probsText = (lastAssessment.probabilities || [])
        .map((p) => `- ${p.label}: ${p.percentage}%`)
        .join('\n');
    const content = [
        'MindConnect AI — Assessment Summary (Non-Diagnostic)',
        `Date: ${new Date().toISOString()}`,
        `Result: ${lastAssessment.class_name} (${lastAssessment.confidence}% confidence)`,
        '',
        'Probability Breakdown:',
        probsText,
        '',
        lastAssessment.explanation || '',
        '',
        'Disclaimer: Educational demo only — not a medical diagnosis.',
    ].join('\n');

    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'mindconnect_assessment_summary.txt';
    a.click();
    URL.revokeObjectURL(url);
}

// --- Event Listeners ---
sendButton.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (event) => {
    if (event.key === 'Enter') sendMessage();
});

['optimism', 'sexual_activity', 'concentration'].forEach((id) => {
    const input = document.getElementById(id);
    const labelId = id === 'sexual_activity' ? 'sexual-activity-value' : `${id}-value`;
    const valueEl = document.getElementById(labelId);
    input.addEventListener('input', (e) => {
        valueEl.textContent = e.target.value;
    });
    valueEl.textContent = input.value;
});

symptomForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const userInputs = {
        mood_swing: document.querySelector('input[name="mood_swing"]:checked').value,
        sexual_activity: parseInt(document.getElementById('sexual_activity').value, 10),
        optimism: parseInt(document.getElementById('optimism').value, 10),
        sadness: document.getElementById('sadness').value,
        exhausted: document.getElementById('exhausted').value,
        authority_respect: document.querySelector('input[name="authority_respect"]:checked').value,
        euphoric: document.getElementById('euphoric').value,
        suicidal_thoughts: document.querySelector('input[name="suicidal_thoughts"]:checked').value,
        sleep_disorder: document.getElementById('sleep_disorder').value,
        concentration: parseInt(document.getElementById('concentration').value, 10),
    };
    sendPredictionRequest(userInputs);
});

skipFormButton.addEventListener('click', () => {
    enableChatbot();
    appendMessage('You have skipped the assessment. Feel free to chat with me!', 'bot');
});

backToAssessmentButton.addEventListener('click', disableChatbotAndShowForm);
clearChatButton.addEventListener('click', resetChatMessages);
downloadSummaryButton.addEventListener('click', downloadSummary);

window.onload = () => {
    disableChatbotAndShowForm();
    checkServerHealth();
};
