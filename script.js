// --- DOM Element References ---
const chatHistory = document.getElementById('chat-history');
const userInput = document.getElementById('user-input');
const sendButton = document.getElementById('send-button');
const loadingIndicator = document.getElementById('loading-indicator');
const symptomForm = document.getElementById('symptom-form');
const predictionResultDiv = document.getElementById('prediction-result');
const skipFormButton = document.getElementById('skip-form-button');
const backToAssessmentButton = document.getElementById('back-to-assessment-button');
const assessmentFormContainer = document.getElementById('assessment-form-container');
const chatContainer = document.getElementById('chat-container');
const mainContainer = document.getElementById('main-container');

// --- Configuration (API key stays strictly on the Flask backend!) ---
const API_BASE = window.location.protocol === 'file:' ? 'http://127.0.0.1:5000' : '';
const CHAT_API_URL = `${API_BASE}/api/chat`;
const PREDICTION_API_URL = `${API_BASE}/predict`;

// --- Chat History Management ---
let chatContext = [];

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

// --- UI State Management ---
function enableChatbot() {
    userInput.disabled = false;
    sendButton.disabled = false;
    userInput.focus();

    assessmentFormContainer.classList.add('hidden', 'lg:w-0');
    assessmentFormContainer.classList.remove('lg:w-3/4');

    mainContainer.classList.remove('lg:space-x-6');

    chatContainer.classList.remove('lg:w-1/4');
    chatContainer.classList.add('w-full', 'lg:w-full', 'max-w-4xl');

    chatHistory.classList.remove('h-[35vh]', 'min-h-[35vh]');
    chatHistory.classList.add('h-[calc(100vh-240px)]');

    predictionResultDiv.classList.add('hidden');
    backToAssessmentButton.classList.remove('hidden');
}

function disableChatbotAndShowForm() {
    userInput.disabled = true;
    sendButton.disabled = true;

    assessmentFormContainer.classList.remove('hidden', 'lg:w-0');
    assessmentFormContainer.classList.add('lg:w-3/4');

    mainContainer.classList.add('lg:space-x-6');

    chatContainer.classList.remove('w-full', 'lg:w-full', 'max-w-4xl');
    chatContainer.classList.add('lg:w-1/4');

    chatHistory.classList.remove('h-[calc(100vh-240px)]');
    chatHistory.classList.add('h-[35vh]', 'min-h-[35vh]');

    backToAssessmentButton.classList.add('hidden');
    predictionResultDiv.classList.add('hidden');

    chatContext = [];
    chatHistory.innerHTML = '';
    appendMessage(
        "Hello! I'm MindConnect AI. Please answer the questions on the left or skip them to start chatting with me. I'm here to support you.",
        'bot'
    );
}

// --- Chat UI Functions ---
function appendMessage(message, sender) {
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('flex', sender === 'user' ? 'justify-end' : 'justify-start');

    const messageBubble = document.createElement('div');
    messageBubble.classList.add(
        'p-3',
        'rounded-lg',
        'max-w-[80%]',
        'shadow-sm',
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
    if (!prompt) return;

    if (userInput.disabled) {
        appendMessage('Please complete the assessment or skip the questions to use the chatbot.', 'bot');
        return;
    }

    appendMessage(prompt, 'user');
    userInput.value = '';

    loadingIndicator.classList.remove('hidden');
    sendButton.disabled = true;

    try {
        chatContext.push({ role: 'user', parts: [{ text: prompt }] });

        const response = await fetch(CHAT_API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ contents: chatContext }),
        });

        const result = await response.json();
        if (!response.ok) {
            throw new Error(result.error || `API error: ${response.status}`);
        }

        const botResponse = result.reply;
        if (botResponse) {
            appendMessage(botResponse, 'bot');
            chatContext.push({ role: 'model', parts: [{ text: botResponse }] });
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

        const predictionText = result.prediction;
        const confidenceText = result.confidence !== undefined ? ` (Confidence: ${result.confidence}%)` : '';
        const explanationText = result.explanation || 'No detailed explanation available.';

        let message = `**Assessment Summary**${confidenceText}\n${predictionText}\n\n**Explanation**\n${explanationText}`;
        if (result.crisis_note) {
            message +=
                '\n\n**Support Resources:** If you are experiencing thoughts of self-harm or feel overwhelmed, please reach out to a trusted person, a mental health professional, or your local crisis helpline immediately (e.g., 988 in the US/Canada, 111/999 in the UK, or Kaan Pete Roi in Bangladesh: 01779-554391).';
        }

        appendMessage(message, 'bot');

        predictionResultDiv.textContent = `Result: ${predictionText.split('!')[0]}`;
        predictionResultDiv.classList.remove('hidden');
        predictionResultDiv.classList.add('bg-green-100', 'text-green-800');

        enableChatbot();
    } catch (error) {
        console.error('Error fetching prediction:', error);
        appendMessage(`Error getting prediction: ${error.message}. Please ensure the Flask server is running.`, 'bot');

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

// --- Event Listeners and Initial Setup ---
sendButton.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (event) => {
    if (event.key === 'Enter') {
        sendMessage();
    }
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
        authority_respect: document.querySelector('input[name="authority_respect"]:checked').value,
        suicidal_thoughts: document.querySelector('input[name="suicidal_thoughts"]:checked').value,
        optimism: parseInt(document.getElementById('optimism').value, 10),
        sexual_activity: parseInt(document.getElementById('sexual_activity').value, 10),
        concentration: parseInt(document.getElementById('concentration').value, 10),
        sadness: document.getElementById('sadness').value,
        exhausted: document.getElementById('exhausted').value,
        euphoric: document.getElementById('euphoric').value,
        sleep_disorder: document.getElementById('sleep_disorder').value,
    };

    sendPredictionRequest(userInputs);
});

skipFormButton.addEventListener('click', () => {
    enableChatbot();
    appendMessage('You have skipped the assessment. Feel free to chat with me!', 'bot');
});

backToAssessmentButton.addEventListener('click', () => {
    disableChatbotAndShowForm();
});

window.onload = () => {
    disableChatbotAndShowForm();
};
