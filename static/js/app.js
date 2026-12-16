(() => {
    "use strict";

    const API_URL = "/chat";
    const THEME_KEY = "personalassistant-theme";
    const ACTIVE_CONVERSATION_KEY = "personalassistant-active-conversation";

    const messages = document.getElementById("messages");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("message-input");
    const sendButton = document.getElementById("send-button");
    const themeToggle = document.getElementById("theme-toggle");
    const themeIcon = themeToggle?.querySelector(".theme-icon");
    const themeLabel = themeToggle?.querySelector(".theme-label");
    const historyList = document.getElementById("history-list");
    const tasksPanel = document.getElementById("tasks-panel");
    const memoryPanel = document.getElementById("memory-panel");

    let isLoading = false;
    let activeConversationId = null;
    let conversations = [];
    let taskFilter = "all";

    // -----------------------------------------------------------------------
    // Shared helpers
    // -----------------------------------------------------------------------

    async function apiRequest(url, options = {}) {
        const response = await fetch(url, {
            ...options,
            headers: {
                ...(options.body ? { "Content-Type": "application/json" } : {}),
                ...(options.headers || {})
            }
        });

        let data = {};
        try {
            data = await response.json();
        } catch (_) {
            if (!response.ok) {
                throw new Error(`Request failed (${response.status}).`);
            }
        }

        if (!response.ok) {
            const detail = data?.detail;
            throw new Error(
                typeof detail === "string" ? detail : `Request failed (${response.status}).`
            );
        }
        return data;
    }

    function makeElement(tag, className, text) {
        const element = document.createElement(tag);
        if (className) element.className = className;
        if (text !== undefined) element.textContent = String(text);
        return element;
    }

    function setActivePanel(panelName) {
        document.querySelectorAll(".nav-item").forEach(button => {
            button.classList.toggle("active", button.dataset.panel === panelName);
        });
        document.querySelectorAll(".panel").forEach(panel => {
            panel.classList.toggle("active", panel.id === `${panelName}-panel`);
        });

        const titles = {
            chat: "Chat",
            memory: "Personal memory",
            tasks: "Tasks"
        };
        const pageTitle = document.getElementById("page-title");
        if (pageTitle) pageTitle.textContent = titles[panelName] || "Workspace";
    }

    // -----------------------------------------------------------------------
    // Theme
    // -----------------------------------------------------------------------

    function applyTheme(theme) {
        const selected = theme === "dark" ? "dark" : "light";
        document.documentElement.dataset.theme = selected;

        try {
            localStorage.setItem(THEME_KEY, selected);
        } catch (_) {
            // Theme still works for the current page if storage is unavailable.
        }

        const dark = selected === "dark";
        if (themeIcon) themeIcon.textContent = dark ? "☀" : "☾";
        if (themeLabel) themeLabel.textContent = dark ? "Light mode" : "Dark mode";
        themeToggle?.setAttribute(
            "aria-label",
            dark ? "Switch to light theme" : "Switch to dark theme"
        );
        document.querySelector('meta[name="theme-color"]')
            ?.setAttribute("content", dark ? "#101114" : "#ffffff");
    }

    function initializeTheme() {
        let savedTheme = "light";
        try {
            savedTheme = localStorage.getItem(THEME_KEY) || "light";
        } catch (_) {
            // Use light theme by default.
        }
        applyTheme(savedTheme);
    }

    themeToggle?.addEventListener("click", () => {
        const nextTheme =
            document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(nextTheme);
    });

    // -----------------------------------------------------------------------
    // Chat rendering
    // -----------------------------------------------------------------------

    function scrollToBottom() {
        messages.scrollTo({
            top: messages.scrollHeight,
            behavior: "smooth"
        });
    }

    function showWelcome() {
        messages.replaceChildren();

        const welcome = makeElement("div", "welcome");
        welcome.id = "welcome";

        const badge = makeElement("div", "welcome-badge");
        const sparkle = makeElement("span", "welcome-sparkle", "✳");
        badge.append(sparkle, document.createTextNode(" YOUR PERSONAL AI"));

        const heading = makeElement("h1");
        heading.append("What can I help you", document.createElement("br"));
        heading.append(makeElement("span", "", "with today?"));

        const description = makeElement(
            "p",
            "",
            "Ask questions, explore your knowledge base, or get help organizing your work."
        );

        const suggestions = makeElement("div", "suggestion-grid");
        const suggestionItems = [
            ["✳", "violet", "Start a conversation", "Say hello to your assistant", "Hello"],
            ["⌕", "blue", "Explore your knowledge", "Ask a question from your documents", "What is machine learning?"],
            ["✓", "green", "Organize your day", "Get help with your tasks", "Help me manage my tasks"]
        ];

        suggestionItems.forEach(([symbol, color, title, subtitle, query]) => {
            const button = makeElement("button", "suggestion-card");
            button.type = "button";

            const icon = makeElement("span", `suggestion-icon ${color}`, symbol);
            const copy = makeElement("span");
            copy.append(
                makeElement("strong", "", title),
                makeElement("small", "", subtitle)
            );
            const arrow = makeElement("span", "suggestion-arrow", "↗");

            button.append(icon, copy, arrow);
            button.addEventListener("click", () => sendMessage(query));
            suggestions.appendChild(button);
        });

        welcome.append(badge, heading, description, suggestions);
        messages.appendChild(welcome);
    }

    function addMessage(role, content) {
        const row = makeElement("article", `message-row ${role}`);
        const avatar = makeElement(
            "div",
            "message-avatar",
            role === "user" ? "You" : "✳"
        );
        avatar.setAttribute("aria-hidden", "true");

        const body = makeElement("div", "message-body");
        const meta = makeElement(
            "div",
            "message-meta",
            role === "user" ? "You" : "PersonalAssistant"
        );

        const messageText = makeElement("div", "message-content");
        // Preserve actual newlines and also handle literal escaped "\n" from
        // older response formatting. Sources are intentionally not displayed.
        messageText.style.whiteSpace = "pre-wrap";
        const normalizedContent = String(content ?? "").replace(/\\n/g, "\n");
        messageText.textContent = normalizedContent;

        body.append(meta, messageText);
        row.append(avatar, body);
        messages.appendChild(row);
        scrollToBottom();
        return row;
    }

    function showTyping() {
        const row = makeElement("div", "typing-row");
        row.id = "typing-indicator";
        row.setAttribute("role", "status");
        row.setAttribute("aria-label", "PersonalAssistant is thinking");

        const avatar = makeElement("div", "message-avatar", "✳");
        const card = makeElement("div", "typing-card");
        const label = makeElement(
            "div",
            "typing-label",
            "PersonalAssistant is thinking"
        );
        const dots = makeElement("div", "typing-indicator");

        for (let index = 0; index < 3; index += 1) {
            dots.appendChild(document.createElement("span"));
        }

        card.append(label, dots);
        row.append(avatar, card);
        messages.appendChild(row);
        scrollToBottom();
    }

    function removeTyping() {
        document.getElementById("typing-indicator")?.remove();
    }

    async function sendMessage(rawQuery) {
        const query = String(rawQuery ?? "").trim();
        if (!query || isLoading) return;

        isLoading = true;
        if (sendButton) sendButton.disabled = true;
        input.disabled = true;

        if (messages.querySelector(".welcome")) messages.replaceChildren();

        addMessage("user", query);
        input.value = "";
        input.style.height = "auto";
        showTyping();

        try {
            if (!activeConversationId) {
                await createNewConversation(false);
            }

            const data = await apiRequest(API_URL, {
                method: "POST",
                body: JSON.stringify({ query, conversation_id: activeConversationId })
            });

            removeTyping();
            addMessage(
                "assistant",
                data?.answer || "I couldn't generate an answer."
            );
            await loadConversations();
        } catch (error) {
            removeTyping();
            addMessage(
                "assistant",
                `I couldn't complete that request. ${error.message || "Please check that the backend is running and try again."}`
            );
        } finally {
            isLoading = false;
            if (sendButton) sendButton.disabled = false;
            input.disabled = false;
            input.focus();
        }
    }

    // -----------------------------------------------------------------------
    // Conversation history and sidebar
    // -----------------------------------------------------------------------

    function conversationLabel(conversation) {
        const topic = conversation.current_topic;
        if (topic && String(topic).trim()) return String(topic).trim();

        const count = Number(conversation.turn_count || 0);
        return count ? `Conversation (${count} messages)` : "New conversation";
    }

    function renderConversationList() {
        if (!historyList) return;
        historyList.replaceChildren();

        if (!conversations.length) {
            historyList.appendChild(
                makeElement("div", "history-empty", "No recent conversations")
            );
            return;
        }

        conversations.forEach(conversation => {
            const id = String(conversation.conversation_id);
            const item = makeElement("div", "history-item");
            item.classList.toggle("active", id === activeConversationId);

            const openButton = makeElement(
                "button",
                "history-item-button",
                conversationLabel(conversation)
            );
            openButton.type = "button";
            openButton.title = conversationLabel(conversation);
            openButton.addEventListener("click", () => openConversation(id));

            const deleteButton = makeElement("button", "history-delete", "×");
            deleteButton.type = "button";
            deleteButton.title = "Delete conversation";
            deleteButton.setAttribute("aria-label", "Delete conversation");
            deleteButton.addEventListener("click", event => {
                event.stopPropagation();
                removeConversation(id);
            });

            item.append(openButton, deleteButton);
            historyList.appendChild(item);
        });
    }

    async function loadConversations() {
        const data = await apiRequest("/api/conversations");
        conversations = Array.isArray(data.conversations) ? data.conversations : [];
        renderConversationList();
    }

    async function openConversation(conversationId) {
        if (isLoading) return;

        try {
            await apiRequest(
                `/api/conversations/${encodeURIComponent(conversationId)}/activate`,
                { method: "POST" }
            );
            activeConversationId = conversationId;

            try {
                localStorage.setItem(ACTIVE_CONVERSATION_KEY, conversationId);
            } catch (_) {
                // Current session remains functional without local storage.
            }

            const data = await apiRequest(
                `/api/conversations/${encodeURIComponent(conversationId)}`
            );

            messages.replaceChildren();
            const turns = Array.isArray(data.turns) ? data.turns : [];
            if (!turns.length) {
                showWelcome();
            } else {
                turns.forEach(turn => {
                    addMessage("user", turn.query);
                    addMessage("assistant", turn.answer);
                });
            }

            setActivePanel("chat");
            renderConversationList();
            closeSidebar();
        } catch (error) {
            addMessage("assistant", `Unable to open conversation: ${error.message}`);
        }
    }

    async function createNewConversation(showPanel = true) {
        const data = await apiRequest("/api/conversations", {
            method: "POST"
        });

        activeConversationId = data.conversation_id;
        try {
            localStorage.setItem(ACTIVE_CONVERSATION_KEY, activeConversationId);
        } catch (_) {
            // Current session remains functional without local storage.
        }

        messages.replaceChildren();
        showWelcome();

        await loadConversations();
        if (showPanel) setActivePanel("chat");
        return activeConversationId;
    }

    async function removeConversation(conversationId) {
        if (isLoading) return;

        const selected = conversations.find(
            item => String(item.conversation_id) === String(conversationId)
        );
        const label = selected ? conversationLabel(selected) : "this conversation";

        if (!window.confirm(`Delete "${label}"? This cannot be undone.`)) return;

        try {
            await apiRequest(
                `/api/conversations/${encodeURIComponent(conversationId)}`,
                { method: "DELETE" }
            );

            if (String(conversationId) === String(activeConversationId)) {
                activeConversationId = null;
                try {
                    localStorage.removeItem(ACTIVE_CONVERSATION_KEY);
                } catch (_) {
                    // Ignore unavailable storage.
                }

                // The backend conversation manager creates a replacement
                // automatically when its active conversation is deleted.
                await loadConversations();

                if (conversations.length) {
                    const replacement = conversations.find(
                        item => Number(item.turn_count || 0) === 0
                    ) || conversations[0];
                    await openConversation(String(replacement.conversation_id));
                } else {
                    // Fallback for a manager implementation that does not
                    // automatically create a replacement conversation.
                    await createNewConversation(false);
                }
            } else {
                await loadConversations();
            }
        } catch (error) {
            window.alert(`Unable to delete conversation: ${error.message}`);
        }
    }

    // -----------------------------------------------------------------------
    // Task panel
    // -----------------------------------------------------------------------

    function buildTasksPanel() {
        if (!tasksPanel) return;

        tasksPanel.replaceChildren();
        const wrapper = makeElement("div", "workspace-content task-workspace");
        const heading = makeElement("div", "workspace-heading");
        heading.append(
            makeElement("h2", "", "My tasks"),
            makeElement("p", "", "Create, organise, complete, and remove your tasks.")
        );

        const formElement = makeElement("form", "task-create-form");
        const taskInput = makeElement("input", "task-input");
        taskInput.type = "text";
        taskInput.name = "title";
        taskInput.maxLength = 500;
        taskInput.placeholder = "What do you need to do?";
        taskInput.required = true;

        const addButton = makeElement("button", "task-add-button", "Add task");
        addButton.type = "submit";
        formElement.append(taskInput, addButton);

        const controls = makeElement("div", "task-controls");
        const filter = makeElement("select", "task-filter");
        filter.setAttribute("aria-label", "Filter tasks");
        [
            ["all", "All tasks"],
            ["pending", "Pending"],
            ["completed", "Completed"]
        ].forEach(([value, label]) => {
            const option = makeElement("option", "", label);
            option.value = value;
            filter.appendChild(option);
        });
        filter.value = taskFilter;
        filter.addEventListener("change", () => {
            taskFilter = filter.value;
            loadTasks();
        });

        const refreshButton = makeElement("button", "task-refresh-button", "Refresh");
        refreshButton.type = "button";
        refreshButton.addEventListener("click", loadTasks);
        controls.append(filter, refreshButton);

        const summary = makeElement("div", "task-summary");
        summary.id = "task-summary";
        const list = makeElement("div", "task-list");
        list.id = "task-list";
        const error = makeElement("p", "task-error");
        error.id = "task-error";
        error.hidden = true;

        formElement.addEventListener("submit", async event => {
            event.preventDefault();
            const title = taskInput.value.trim();
            if (!title) return;

            addButton.disabled = true;
            try {
                await apiRequest("/api/tasks", {
                    method: "POST",
                    body: JSON.stringify({ title })
                });
                taskInput.value = "";
                await loadTasks();
            } catch (requestError) {
                showTaskError(requestError.message);
            } finally {
                addButton.disabled = false;
                taskInput.focus();
            }
        });

        wrapper.append(heading, formElement, controls, summary, error, list);
        tasksPanel.appendChild(wrapper);
    }

    function showTaskError(message) {
        const error = document.getElementById("task-error");
        if (!error) return;
        error.textContent = message;
        error.hidden = false;
    }

    async function loadTasks() {
        const list = document.getElementById("task-list");
        const summary = document.getElementById("task-summary");
        const error = document.getElementById("task-error");
        if (!list || !summary) return;

        error.hidden = true;
        list.replaceChildren(makeElement("p", "task-loading", "Loading tasks…"));

        try {
            const data = await apiRequest("/api/tasks?status=all");
            const allTasks = Array.isArray(data.tasks) ? data.tasks : [];
            const pendingCount = allTasks.filter(task => task.status === "pending").length;
            const completedCount = allTasks.filter(task => task.status === "completed").length;
            const tasks = taskFilter === "all"
                ? allTasks
                : allTasks.filter(task => task.status === taskFilter);

            summary.replaceChildren();
            [
                ["Total tasks", allTasks.length, "total"],
                ["Pending", pendingCount, "pending"],
                ["Completed", completedCount, "completed"]
            ].forEach(([label, count, type]) => {
                const card = makeElement("div", `task-stat ${type}`);
                card.append(
                    makeElement("span", "task-stat-label", label),
                    makeElement("strong", "task-stat-value", count)
                );
                summary.appendChild(card);
            });
            list.replaceChildren();

            if (!tasks.length) {
                list.appendChild(
                    makeElement("p", "task-empty", "No tasks found. Add your first task above.")
                );
                return;
            }

            tasks.forEach(task => {
                const row = makeElement("article", `task-row ${task.status}`);
                const main = makeElement("div", "task-main");

                const title = makeElement("div", "task-title", task.title);
                const meta = makeElement(
                    "div",
                    "task-meta",
                    `#${task.id} · ${task.status}`
                );
                main.append(title, meta);

                const actions = makeElement("div", "task-actions");
                if (task.status !== "completed") {
                    const completeButton = makeElement(
                        "button",
                        "task-complete-button",
                        "Complete"
                    );
                    completeButton.type = "button";
                    completeButton.addEventListener("click", async () => {
                        completeButton.disabled = true;
                        try {
                            await apiRequest(`/api/tasks/${task.id}/complete`, {
                                method: "PATCH"
                            });
                            await loadTasks();
                        } catch (requestError) {
                            showTaskError(requestError.message);
                            completeButton.disabled = false;
                        }
                    });
                    actions.appendChild(completeButton);
                }

                const deleteButton = makeElement("button", "task-delete-button", "Delete");
                deleteButton.type = "button";
                deleteButton.addEventListener("click", async () => {
                    deleteButton.disabled = true;
                    try {
                        await apiRequest(`/api/tasks/${task.id}`, {
                            method: "DELETE"
                        });
                        await loadTasks();
                    } catch (requestError) {
                        showTaskError(requestError.message);
                        deleteButton.disabled = false;
                    }
                });
                actions.appendChild(deleteButton);

                row.append(main, actions);
                list.appendChild(row);
            });
        } catch (requestError) {
            list.replaceChildren();
            summary.textContent = "";
            showTaskError(`Unable to load tasks: ${requestError.message}`);
        }
    }

    // -----------------------------------------------------------------------
    // Personal memory panel (connects the existing memory API)
    // -----------------------------------------------------------------------

    function buildMemoryPanel() {
        if (!memoryPanel) return;

        memoryPanel.replaceChildren();

        const wrapper = makeElement("div", "workspace-content memory-workspace");
        const heading = makeElement("div", "workspace-heading");
        heading.append(
            makeElement("span", "eyebrow", "PERSONAL KNOWLEDGE"),
            makeElement("h2", "", "Personal memory"),
            makeElement(
                "p",
                "",
                "Review and manage the information your assistant has saved about you."
            )
        );

        const overview = makeElement("section", "memory-overview");
        const overviewIcon = makeElement("div", "memory-overview-icon", "◇");
        const overviewCopy = makeElement("div", "memory-overview-copy");
        overviewCopy.append(
            makeElement("strong", "", "Saved facts"),
            makeElement("span", "", "Information available to your assistant")
        );
        const count = makeElement("strong", "memory-count", "0");
        count.id = "memory-count";
        overview.append(overviewIcon, overviewCopy, count);

        const addDetails = makeElement("details", "memory-add-details");
        const addSummary = makeElement("summary", "", "＋  Add a fact manually");
        const formElement = makeElement("form", "memory-create-form");

        const keyField = makeElement("label", "memory-field");
        keyField.append(makeElement("span", "", "Category"));
        const keyInput = makeElement("input", "memory-key-input");
        keyInput.placeholder = "e.g. skills, education, projects";
        keyInput.maxLength = 100;
        keyInput.required = true;
        keyField.appendChild(keyInput);

        const valueField = makeElement("label", "memory-field");
        valueField.append(makeElement("span", "", "Information"));
        const valueInput = makeElement("textarea", "memory-value-input");
        valueInput.placeholder = "Enter the fact you want your assistant to remember";
        valueInput.maxLength = 2000;
        valueInput.rows = 3;
        valueInput.required = true;
        valueField.appendChild(valueInput);

        const saveButton = makeElement("button", "memory-save-button", "Save fact");
        saveButton.type = "submit";
        formElement.append(keyField, valueField, saveButton);
        addDetails.append(addSummary, formElement);

        const listHeader = makeElement("div", "memory-list-header");
        listHeader.append(
            makeElement("h3", "", "Your saved information"),
            makeElement("span", "memory-private-label", "Stored locally")
        );

        const searchInput = makeElement("input", "memory-search");
        searchInput.type = "search";
        searchInput.placeholder = "Search saved facts…";
        searchInput.setAttribute("aria-label", "Search saved facts");

        const error = makeElement("p", "memory-error");
        error.id = "memory-error";
        error.hidden = true;

        const list = makeElement("div", "memory-list");
        list.id = "memory-list";

        formElement.addEventListener("submit", async event => {
            event.preventDefault();
            const factKey = keyInput.value.trim();
            const factValue = valueInput.value.trim();
            if (!factKey || !factValue) return;

            saveButton.disabled = true;
            error.hidden = true;
            try {
                await apiRequest("/api/memory", {
                    method: "POST",
                    body: JSON.stringify({
                        fact_key: factKey,
                        fact_value: factValue
                    })
                });
                keyInput.value = "";
                valueInput.value = "";
                addDetails.open = false;
                await loadMemory();
            } catch (requestError) {
                error.textContent = requestError.message;
                error.hidden = false;
            } finally {
                saveButton.disabled = false;
            }
        });

        searchInput.addEventListener("input", () => loadMemory(searchInput.value));

        wrapper.append(heading, overview, addDetails, listHeader, searchInput, error, list);
        memoryPanel.appendChild(wrapper);
    }

    async function loadMemory(searchTerm = "") {
        const list = document.getElementById("memory-list");
        const error = document.getElementById("memory-error");
        const count = document.getElementById("memory-count");
        if (!list) return;

        if (error) error.hidden = true;
        list.replaceChildren(makeElement("p", "memory-loading", "Loading saved information…"));

        try {
            const data = await apiRequest("/api/memory");
            const facts = data.facts || {};
            const entries = Object.entries(facts);
            if (count) count.textContent = String(entries.length);

            const normalizedSearch = String(searchTerm).trim().toLowerCase();
            const visibleEntries = entries.filter(([key, value]) =>
                `${key} ${value}`.toLowerCase().includes(normalizedSearch)
            );

            list.replaceChildren();
            if (!visibleEntries.length) {
                list.appendChild(
                    makeElement(
                        "p",
                        "memory-empty",
                        entries.length
                            ? "No saved facts match your search."
                            : "No personal facts saved yet. Add a fact above to get started."
                    )
                );
                return;
            }

            visibleEntries.forEach(([key, value]) => {
                const row = makeElement("article", "memory-row");
                const content = makeElement("div", "memory-fact");
                const label = key.replace(/[_-]+/g, " ");
                content.append(
                    makeElement("span", "memory-fact-category", label),
                    makeElement("p", "memory-fact-value", value),
                    makeElement("span", "memory-fact-source", "Manually saved")
                );

                const deleteButton = makeElement("button", "memory-delete-button", "Delete");
                deleteButton.type = "button";
                deleteButton.addEventListener("click", async () => {
                    if (!window.confirm(`Delete the saved fact "${label}"?`)) return;
                    deleteButton.disabled = true;
                    try {
                        await apiRequest(`/api/memory/${encodeURIComponent(key)}`, {
                            method: "DELETE"
                        });
                        await loadMemory(
                            document.querySelector(".memory-search")?.value || ""
                        );
                    } catch (requestError) {
                        if (error) {
                            error.textContent = requestError.message;
                            error.hidden = false;
                        }
                        deleteButton.disabled = false;
                    }
                });

                row.append(content, deleteButton);
                list.appendChild(row);
            });
        } catch (requestError) {
            list.replaceChildren();
            if (error) {
                error.textContent = `Unable to load memory: ${requestError.message}`;
                error.hidden = false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Events and startup
    // -----------------------------------------------------------------------

    form.addEventListener("submit", event => {
        event.preventDefault();
        sendMessage(input.value);
    });

    input.addEventListener("keydown", event => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            form.requestSubmit();
        }
    });

    input.addEventListener("input", () => {
        input.style.height = "auto";
        input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
    });

    document.getElementById("new-chat")?.addEventListener("click", async () => {
        if (isLoading) return;
        try {
            await createNewConversation();
            input.value = "";
            input.style.height = "auto";
            input.focus();
            closeSidebar();
        } catch (error) {
            window.alert(`Unable to start a new chat: ${error.message}`);
        }
    });

    document.querySelectorAll(".nav-item").forEach(button => {
        button.addEventListener("click", () => {
            const panelName = button.dataset.panel;
            setActivePanel(panelName);
            if (panelName === "tasks") loadTasks();
            if (panelName === "memory") loadMemory();
            closeSidebar();
        });
    });

    const mobileMenu = document.getElementById("mobile-menu");
    const sidebarClose = document.getElementById("sidebar-close");
    const sidebarOverlay = document.getElementById("sidebar-overlay");

    function closeSidebar() {
        document.body.classList.remove("sidebar-open");
    }

    mobileMenu?.addEventListener("click", () => {
        document.body.classList.add("sidebar-open");
    });
    sidebarClose?.addEventListener("click", closeSidebar);
    sidebarOverlay?.addEventListener("click", closeSidebar);

    async function initializeWorkspace() {
        initializeTheme();
        buildTasksPanel();
        buildMemoryPanel();

        try {
            await loadConversations();

            let savedId = null;
            try {
                savedId = localStorage.getItem(ACTIVE_CONVERSATION_KEY);
            } catch (_) {
                // Continue without local storage.
            }

            const savedExists = savedId && conversations.some(
                item => String(item.conversation_id) === savedId
            );

            if (savedExists) {
                await openConversation(savedId);
            } else if (conversations.length) {
                const firstWithHistory = conversations.find(
                    item => Number(item.turn_count || 0) > 0
                );
                const selected = firstWithHistory || conversations[0];
                await openConversation(String(selected.conversation_id));
            } else {
                await createNewConversation(false);
            }
        } catch (error) {
            showWelcome();
            addMessage(
                "assistant",
                `The interface loaded, but it couldn't connect to the conversation API: ${error.message}`
            );
        }
    }

    initializeWorkspace();
})();
