document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const chatForm = document.getElementById('chat-form');
    const queryInput = document.getElementById('query-input');
    const sendBtn = document.getElementById('send-btn');
    const chatMessages = document.getElementById('chat-messages');
    
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const uploadStatus = document.getElementById('upload-status');
    
    const healthIndicator = document.getElementById('health-indicator');
    const healthDot = healthIndicator.querySelector('.dot');
    const healthText = healthIndicator.querySelector('.text');
    const chunkCount = document.getElementById('chunk-count');

    // Model answers, document text and filenames are untrusted: escape plain
    // text and sanitize rendered markdown before it reaches innerHTML.
    function escapeHtml(value) {
        return String(value ?? '').replace(/[&<>"']/g, ch => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
        }[ch]));
    }

    function renderMarkdown(text) {
        return DOMPurify.sanitize(marked.parse(text || ''));
    }

    // Base API URL (since UI is served from the same server, we can use relative paths)
    const API_BASE = window.location.origin;

    // Adds the X-API-Key header (stored in localStorage) and, on 401, asks for
    // the key once and retries. Servers without API_KEYS set never return 401.
    async function apiFetch(url, options = {}, retried = false) {
        const headers = { ...(options.headers || {}) };
        const key = localStorage.getItem('ragApiKey');
        if (key) headers['X-API-Key'] = key;
        const res = await fetch(url, { ...options, headers });
        if (res.status === 401 && !retried) {
            const entered = window.prompt('This server requires an API key:');
            if (entered) {
                localStorage.setItem('ragApiKey', entered.trim());
                return apiFetch(url, options, true);
            }
        }
        return res;
    }

    // --- Health Check & Documents ---
    const documentList = document.createElement('div');
    documentList.className = 'document-list';
    document.querySelector('.upload-section').appendChild(documentList);

    async function fetchDocuments() {
        try {
            const res = await fetch(`${API_BASE}/documents`);
            if (res.ok) {
                const data = await res.json();
                documentList.innerHTML = '';
                data.documents.forEach(doc => {
                    const docEl = document.createElement('div');
                    docEl.className = 'doc-item';
                    docEl.innerHTML = `
                        <span><i class="fa-solid fa-file"></i> ${escapeHtml(doc)}</span>
                        <i class="fa-solid fa-trash delete-doc" data-doc="${escapeHtml(doc)}"></i>
                    `;
                    documentList.appendChild(docEl);
                });

                document.querySelectorAll('.delete-doc').forEach(btn => {
                    btn.addEventListener('click', async (e) => {
                        const docName = e.target.getAttribute('data-doc');
                        await apiFetch(`${API_BASE}/documents/${encodeURIComponent(docName)}`, { method: 'DELETE' });
                        fetchDocuments();
                        checkHealth();
                    });
                });
            }
        } catch (e) { console.error("Failed to fetch documents"); }
    }

    async function checkHealth() {
        try {
            const res = await fetch(`${API_BASE}/health`);
            const data = await res.json();  // 503 still carries per-dependency checks
            const failing = Object.entries(data.checks || {})
                .filter(([, c]) => c.status !== 'ok').map(([name]) => name);
            healthDot.classList.toggle('online', failing.length === 0);
            healthText.textContent = failing.length ? `Degraded (${failing.join(', ')})` : 'Online';
            if (data.checks && data.checks.bm25) chunkCount.textContent = data.checks.bm25.chunks ?? 0;
            fetchDocuments();
        } catch (e) {
            healthDot.classList.remove('online');
            healthText.textContent = "Offline / Error";
        }
    }
    
    // Initial health check and then every 30s
    checkHealth();
    setInterval(checkHealth, 30000);

    // --- File Upload ---
    uploadArea.addEventListener('click', () => fileInput.click());
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFileUpload(e.target.files[0]);
        }
    });

    async function handleFileUpload(file) {
        uploadStatus.className = 'status-msg';
        uploadStatus.textContent = `Uploading ${file.name}...`;
        
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const res = await apiFetch(`${API_BASE}/ingest`, {
                method: 'POST',
                body: formData
            });
            
            const data = await res.json();
            if (!res.ok) {
                uploadStatus.classList.add('status-error');
                uploadStatus.textContent = data.detail || 'Upload failed.';
            } else {
                // Ingestion is asynchronous: poll the job until it finishes.
                let job = data;
                uploadStatus.textContent = data.duplicate ? 'Already uploaded, checking status...' : 'Queued for indexing...';
                while (job.status === 'queued' || job.status === 'processing') {
                    await new Promise(r => setTimeout(r, 1500));
                    uploadStatus.textContent = `Indexing ${file.name} (${job.status})...`;
                    job = await (await apiFetch(`${API_BASE}${data.status_url}`)).json();
                }
                if (job.status === 'succeeded') {
                    uploadStatus.classList.add('status-success');
                    uploadStatus.textContent = `Indexed ${job.chunks_indexed} chunks${data.duplicate ? ' (already indexed)' : ''}.`;
                } else {
                    uploadStatus.classList.add('status-error');
                    uploadStatus.textContent = `Indexing failed: ${job.error || 'unknown error'}`;
                }
                checkHealth(); // Update chunk count
            }
        } catch (err) {
            uploadStatus.classList.add('status-error');
            uploadStatus.textContent = 'Network error during upload.';
        }
        
        // Hide status after 5s
        setTimeout(() => {
            uploadStatus.className = 'status-msg hidden';
        }, 5000);
    }

    // --- Chat Interface ---
    function appendMessage(role, text, sources = [], chunks = [], latency = null, attempts = null) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${role}`;
        
        const icon = role === 'user' ? 'fa-user' : 'fa-robot';
        
        let contentHtml = `<div class="msg-text">${renderMarkdown(text)}</div>`;
        
        if (attempts && attempts > 1) {
            contentHtml += `<small style="color:var(--highlight); font-size:0.7rem; margin-top:5px; display:block;">Agentic Retry: Refined search (${attempts} attempts)</small>`;
        }

        if (latency) {
            contentHtml += `<small style="color:var(--text-muted); font-size:0.7rem; margin-top:10px; display:block;">Latency: ${(latency/1000).toFixed(2)}s</small>`;
        }
        
        if (chunks.length > 0) {
            let chunksHtml = '<div class="sources-container"><div class="sources-header"><i class="fa-solid fa-book-open"></i> Retrieved Context</div>';
            chunks.forEach(chunk => {
                let badge = "[TEXT]";
                if (chunk.metadata.chunk_type === 'visual') badge = "[FIGURE]";
                if (chunk.metadata.chunk_type === 'table') badge = "[TABLE]";
                if (chunk.metadata.chunk_type === 'graph') badge = "[GRAPH]";

                chunksHtml += `
                <div class="chunk">
                    <div class="chunk-meta">
                        <span>Source: ${escapeHtml(chunk.metadata.source)} <b>${badge}</b></span>
                        <span>Score: ${chunk.rerank_score ? chunk.rerank_score.toFixed(2) : 'N/A'}</span>
                    </div>
                    <div class="chunk-text">${escapeHtml(chunk.text)}</div>
                </div>`;
            });
            chunksHtml += '</div>';
            contentHtml += chunksHtml;
        }

        msgDiv.innerHTML = `
            <div class="avatar"><i class="fa-solid ${icon}"></i></div>
            <div class="message-content">${contentHtml}</div>
        `;
        
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return msgDiv;
    }

let sessionId = null;

    // Create session on page load
    async function createSession() {
        try {
            const res = await fetch(`${API_BASE}/session`, { method: 'POST' });
            const data = await res.json();
            sessionId = data.session_id;
        } catch(e) { console.error("Failed to create session"); }
    }
    createSession();

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const query = queryInput.value.trim();
        if (!query) return;
        
        // Append User Query
        appendMessage('user', query);
        queryInput.value = '';
        
        // Loading state
        sendBtn.disabled = true;
        const loadingMsg = appendMessage('assistant', '<span class="loading-dots">Searching knowledge base</span>');
        
        try {
            // Using fetch with StreamingResponse from FastAPI
            const res = await apiFetch(`${API_BASE}/query/stream`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query, top_k: 5, session_id: sessionId })
            });

            loadingMsg.remove();
            
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                appendMessage('assistant', `Error ${res.status}: ${err.detail || res.statusText}`);
                return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder('utf-8');
            
            const msgDiv = appendMessage('assistant', '');
            const textEl = msgDiv.querySelector('.msg-text');
            let fullAnswer = "";
            let chunksData = [];
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                // An SSE line can be split across network reads: keep the
                // trailing partial line in the buffer until it is complete.
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        try {
                            const data = JSON.parse(line.substring(6));
                            if (data.type === 'chunks') {
                                chunksData = data.data;
                            } else if (data.type === 'retry') {
                                // The agent judged the last attempt ungrounded and is retrying.
                                fullAnswer = '';
                                textEl.innerHTML = `<span class="loading-dots">Refining search (attempt ${data.data.attempt})</span>`;
                            } else if (data.type === 'error') {
                                fullAnswer += `\n\n⚠️ **Error ${data.status}:** ${data.message}`;
                                textEl.innerHTML = renderMarkdown(fullAnswer);
                            } else if (data.type === 'token') {
                                fullAnswer += data.data;
                                textEl.innerHTML = renderMarkdown(fullAnswer);
                                chatMessages.scrollTop = chatMessages.scrollHeight;
                            } else if (data.type === 'done') {
                                // Add context after done
                                if (chunksData.length > 0) {
                                    let chunksHtml = '<div class="sources-container"><div class="sources-header"><i class="fa-solid fa-book-open"></i> Retrieved Context</div>';
                                    chunksData.forEach(chunk => {
                                        let badge = "[TEXT]";
                                        if (chunk.metadata.chunk_type === 'visual') badge = "[FIGURE]";
                                        if (chunk.metadata.chunk_type === 'table') badge = "[TABLE]";
                                        if (chunk.metadata.chunk_type === 'graph') badge = "[GRAPH]";

                                        chunksHtml += `
                                        <div class="chunk">
                                            <div class="chunk-meta">
                                                <span>Source: ${escapeHtml(chunk.metadata.source)} <b>${badge}</b></span>
                                            </div>
                                            <div class="chunk-text">${escapeHtml(chunk.text)}</div>
                                        </div>`;
                                    });
                                    chunksHtml += '</div>';
                                    const contentEl = msgDiv.querySelector('.message-content');
                                    contentEl.insertAdjacentHTML('beforeend', chunksHtml);
                                }
                            }
                        } catch(e) {}
                    }
                }
            }
        } catch (err) {
            if (loadingMsg.parentNode) loadingMsg.remove();
            appendMessage('assistant', 'Network error while reaching the server.');
        } finally {
            sendBtn.disabled = false;
            queryInput.focus();
        }
    });
});
