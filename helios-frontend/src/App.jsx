import { useEffect, useRef, useState } from 'react'
import keycloak from './keycloak'
import { apiRequest } from './api'
import './App.css'

const MAX_INPUT_LENGTH = 100
const MAX_NEW_TOKENS = 40

async function fetchConversations() {
  return apiRequest('/conversations?limit=50')
}

async function fetchMessages(conversationId) {
  return apiRequest(
    `/conversations/${encodeURIComponent(conversationId)}/messages?limit=100`,
  )
}

function getErrorMessage(error) {
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

function formatConversationDate(value) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) {
    return ''
  }
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
  }).format(date)
}

function App() {
  const [identity, setIdentity] = useState(null)
  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(true)
  const [isLoadingMessages, setIsLoadingMessages] = useState(false)
  const [isSending, setIsSending] = useState(false)
  const [isSidebarOpen, setIsSidebarOpen] = useState(false)
  const [latestMetrics, setLatestMetrics] = useState(null)
  const endOfMessagesRef = useRef(null)
  const conversationLoadIdRef = useRef(0)

  useEffect(() => {
    let isMounted = true

    async function loadWorkspace() {
      try {
        const profile = await apiRequest('/auth/me')
        if (!isMounted) {
          return
        }
        setIdentity(profile)
        setConversations(await fetchConversations())
      } catch (loadError) {
        if (isMounted) {
          setError(getErrorMessage(loadError))
        }
      } finally {
        if (isMounted) {
          setIsLoading(false)
        }
      }
    }

    loadWorkspace()
    return () => {
      isMounted = false
    }
  }, [])

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isSending])

  const username =
    keycloak.tokenParsed?.preferred_username ||
    keycloak.tokenParsed?.name ||
    'HELIOS user'
  const initials = username.trim().charAt(0).toUpperCase() || 'H'
  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeConversationId,
  )
  const canSend = draft.trim().length > 0 && !isSending && !isLoadingMessages

  function startNewConversation() {
    if (isSending) {
      return
    }
    conversationLoadIdRef.current += 1
    setActiveConversationId(null)
    setMessages([])
    setDraft('')
    setError('')
    setIsLoadingMessages(false)
    setLatestMetrics(null)
    setIsSidebarOpen(false)
  }

  async function selectConversation(conversationId) {
    if (isSending) {
      return
    }
    const loadId = ++conversationLoadIdRef.current
    setActiveConversationId(conversationId)
    setMessages([])
    setLatestMetrics(null)
    setError('')
    setIsSidebarOpen(false)
    setIsLoadingMessages(true)
    try {
      const history = await fetchMessages(conversationId)
      if (loadId === conversationLoadIdRef.current) {
        setMessages(history)
      }
    } catch (loadError) {
      if (loadId === conversationLoadIdRef.current) {
        setError(getErrorMessage(loadError))
      }
    } finally {
      if (loadId === conversationLoadIdRef.current) {
        setIsLoadingMessages(false)
      }
    }
  }

  async function handleSend(event) {
    event.preventDefault()
    const message = draft.trim()
    if (!message || !canSend) {
      return
    }

    const selectedConversationId = activeConversationId
    const previousConversationIds = new Set(
      conversations.map((conversation) => conversation.id),
    )
    const localId = crypto.randomUUID()
    const pendingAssistantId = `${localId}-pending`
    setError('')
    setIsSending(true)
    setMessages((currentMessages) => [
      ...currentMessages,
      {
        id: localId,
        role: 'user',
        content: message,
      },
      {
        id: pendingAssistantId,
        role: 'assistant',
        content: '',
        pending: true,
      },
    ])

    const requestBody = {
      message,
      max_new_tokens: MAX_NEW_TOKENS,
    }
    if (selectedConversationId) {
      requestBody.conversation_id = selectedConversationId
    }

    try {
      const response = await apiRequest('/chat', {
        method: 'POST',
        body: JSON.stringify(requestBody),
      })

      setMessages((currentMessages) => [
        ...currentMessages.filter(
          (item) => item.id !== localId && item.id !== pendingAssistantId,
        ),
        response.user_message,
        {
          ...response.assistant_message,
          responseSource: response.response_source,
        },
      ])
      setActiveConversationId(response.conversation.id)
      setDraft('')
      setLatestMetrics({
        messageId: response.assistant_message.id,
        responseSource: response.response_source,
        generatedTokens: response.generated_tokens,
        elapsedSeconds: response.inference_seconds,
      })
      setConversations((currentConversations) => [
        response.conversation,
        ...currentConversations.filter(
          (item) => item.id !== response.conversation.id,
        ),
      ])

      try {
        setConversations(await fetchConversations())
      } catch (refreshError) {
        setError(
          `Reply received, but the conversation list could not refresh: ${getErrorMessage(refreshError)}`,
        )
      }
    } catch (sendError) {
      setMessages((currentMessages) =>
        currentMessages.filter((item) => item.id !== pendingAssistantId),
      )
      setError(getErrorMessage(sendError))

      try {
        const refreshedConversations = await fetchConversations()
        setConversations(refreshedConversations)

        if (selectedConversationId) {
          setMessages(await fetchMessages(selectedConversationId))
        } else {
          const newlyCreatedConversation = refreshedConversations.find(
            (conversation) => !previousConversationIds.has(conversation.id),
          )
          if (newlyCreatedConversation) {
            setActiveConversationId(newlyCreatedConversation.id)
            setMessages(await fetchMessages(newlyCreatedConversation.id))
          } else {
            setMessages((currentMessages) =>
              currentMessages.filter((item) => item.id !== localId),
            )
          }
        }
      } catch (refreshError) {
        setError(
          `${getErrorMessage(sendError)} Conversation history could not refresh: ${getErrorMessage(refreshError)}`,
        )
      }
    } finally {
      setIsSending(false)
    }
  }

  function handleComposerKeyDown(event) {
    if (
      event.key === 'Enter' &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  return (
    <div className={`app-shell${isSidebarOpen ? ' sidebar-open' : ''}`}>
      {isSidebarOpen && (
        <button
          className="sidebar-backdrop"
          type="button"
          aria-label="Close conversation menu"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      <aside className="sidebar" aria-label="Conversation sidebar">
        <a className="brand" href="/" aria-label="HELIOS AI home">
          <span className="brand-mark" aria-hidden="true">
            ☼
          </span>
          <span className="brand-name">HELIOS</span>
          <span className="brand-version">AI</span>
        </a>

        <button
          className="new-chat-button"
          type="button"
          onClick={startNewConversation}
          disabled={isSending}
        >
          <span aria-hidden="true">＋</span>
          <span>New conversation</span>
        </button>

        <div className="conversation-section">
          <div className="section-heading">
            <span>YOUR HISTORY</span>
            {conversations.length > 0 && (
              <span className="conversation-count">{conversations.length}</span>
            )}
          </div>

          {isLoading ? (
            <p className="sidebar-message">Loading your conversations…</p>
          ) : conversations.length === 0 ? (
            <p className="sidebar-message">Your conversations will appear here.</p>
          ) : (
            <nav className="conversation-list" aria-label="Recent conversations">
              {conversations.map((conversation) => (
                <button
                  className={`conversation-item${conversation.id === activeConversationId ? ' is-active' : ''}`}
                  type="button"
                  key={conversation.id}
                  onClick={() => selectConversation(conversation.id)}
                  disabled={isSending}
                  aria-current={
                    conversation.id === activeConversationId ? 'page' : undefined
                  }
                >
                  <span className="conversation-icon" aria-hidden="true">
                    ◷
                  </span>
                  <span className="conversation-copy">
                    <span className="conversation-title">{conversation.title}</span>
                    <span className="conversation-date">
                      {formatConversationDate(conversation.updated_at)}
                    </span>
                  </span>
                </button>
              ))}
            </nav>
          )}
        </div>

        <div className="sidebar-footer">
          <div className="model-status">
            <span className="status-dot" />
            <span>Local model · educational</span>
          </div>
          <div className="profile-row">
            <span className="profile-avatar" aria-hidden="true">
              {initials}
            </span>
            <span className="profile-copy">
              <span className="profile-name">{username}</span>
              <span className="profile-caption">
                {identity ? 'Connected to HELIOS' : 'Connecting securely'}
              </span>
            </span>
            <button
              className="logout-button"
              type="button"
              onClick={() =>
                keycloak.logout({
                  redirectUri: new URL('/', window.location.origin).toString(),
                })
              }
              aria-label="Log out"
              title="Log out"
            >
              ↗
            </button>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <button
            className="mobile-menu-button"
            type="button"
            aria-label="Open conversation menu"
            onClick={() => setIsSidebarOpen(true)}
          >
            ☰
          </button>
          <div className="topbar-title">
            <span className="topbar-eyebrow">HELIOS AI</span>
            <span className="topbar-conversation">
              {activeConversation?.title || 'A space to explore'}
            </span>
          </div>
          <div className="topbar-badge">
            <span className="status-dot" />
            <span>Local inference</span>
          </div>
        </header>

        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button
              type="button"
              aria-label="Dismiss error"
              onClick={() => setError('')}
            >
              ×
            </button>
          </div>
        )}

        <section className="conversation-view" aria-label="Chat conversation">
          {isLoadingMessages ? (
            <div className="conversation-loading" role="status">
              <span className="loading-spinner" />
              <span>Opening conversation…</span>
            </div>
          ) : messages.length === 0 ? (
            <div className="welcome-state">
              <div className="welcome-orbit" aria-hidden="true">
                <span>☼</span>
              </div>
              <p className="welcome-eyebrow">YOUR LOCAL AI COMPANION</p>
              <h1>Ideas start somewhere.</h1>
              <p className="welcome-description">
                Ask a question, explore a concept, or pick up a thought from
                your conversation history.
              </p>
              <div className="suggestion-grid">
                {[
                  'What is a Transformer?',
                  'Explain how tokenization works.',
                  'Help me brainstorm an idea.',
                ].map((suggestion) => (
                  <button
                    className="suggestion-card"
                    type="button"
                    key={suggestion}
                    onClick={() => setDraft(suggestion)}
                  >
                    <span>{suggestion}</span>
                    <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list" role="log" aria-live="polite">
              {messages.map((message) => (
                <article
                  className={`message-row ${message.role === 'user' ? 'user-message' : 'assistant-message'}`}
                  key={message.id}
                >
                  {message.role === 'assistant' && (
                    <span className="message-avatar assistant-avatar" aria-hidden="true">
                      ☼
                    </span>
                  )}
                  <div className="message-body">
                    <div className="message-heading">
                      <span>
                        {message.role === 'user' ? 'You' : 'HELIOS'}
                      </span>
                      {message.role === 'assistant' && (
                        <span className="message-model-label">
                          {message.responseSource === 'knowledge_base'
                            ? 'LOCAL KNOWLEDGE'
                            : message.responseSource === 'model'
                              ? 'LOCAL MODEL'
                              : 'HELIOS RESPONSE'}
                        </span>
                      )}
                    </div>
                    <div className="message-content">
                      {message.pending ? (
                        <span className="thinking-indicator" role="status">
                          <span className="thinking-dots" aria-hidden="true">
                            <i />
                            <i />
                            <i />
                          </span>
                          HELIOS is thinking
                        </span>
                      ) : (
                        message.content
                      )}
                    </div>
                    {latestMetrics?.messageId === message.id && (
                      <div className="message-metrics">
                        {latestMetrics.responseSource === 'knowledge_base'
                          ? 'Retrieved locally · no model tokens'
                          : `${latestMetrics.generatedTokens} tokens · ${latestMetrics.elapsedSeconds.toFixed(2)} sec`}
                      </div>
                    )}
                  </div>
                  {message.role === 'user' && (
                    <span className="message-avatar user-avatar" aria-hidden="true">
                      {initials}
                    </span>
                  )}
                </article>
              ))}
              <div ref={endOfMessagesRef} />
            </div>
          )}
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={handleSend}>
            <label className="sr-only" htmlFor="chat-message">
              Message HELIOS
            </label>
            <textarea
              id="chat-message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Message HELIOS…"
              maxLength={MAX_INPUT_LENGTH}
              rows={1}
              disabled={isSending || isLoadingMessages || isLoading}
            />
            <div className="composer-controls">
              <span className="composer-hint">
                {isSending
                  ? 'Generating locally…'
                  : 'Enter to send · Shift + Enter for a new line'}
              </span>
              <div className="composer-actions">
                <span className="character-count">
                  {draft.length}/{MAX_INPUT_LENGTH}
                </span>
                <button
                  className="send-button"
                  type="submit"
                  disabled={!canSend || isLoading}
                  aria-label="Send message"
                  title="Send message"
                >
                  {isSending ? (
                    <span className="loading-spinner" />
                  ) : (
                    <span aria-hidden="true">↑</span>
                  )}
                </button>
              </div>
            </div>
          </form>
          <p className="disclaimer">
            HELIOS is an educational model. Verify important information.
          </p>
        </footer>
      </main>
    </div>
  )
}

export default App
