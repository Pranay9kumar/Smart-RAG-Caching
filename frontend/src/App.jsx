import { useEffect, useRef, useState } from 'react'

const API_BASE_URL = 'http://127.0.0.1:8000'

async function readError(response) {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail)) return body.detail[0]?.msg || 'Request failed.'
  } catch {
    return 'The backend could not complete the request.'
  }
  return 'The backend could not complete the request.'
}

function App() {
  const [uploadedDocument, setUploadedDocument] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [uploadLoading, setUploadLoading] = useState(false)
  const [answerLoading, setAnswerLoading] = useState(false)
  const [statusMessage, setStatusMessage] = useState('')
  const [errorMessage, setErrorMessage] = useState('')
  const [cacheStats, setCacheStats] = useState(null)
  const chatEndRef = useRef(null)

  async function loadCacheStats() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/cache/stats`)
      if (!response.ok) throw new Error('Could not load cache statistics.')
      setCacheStats(await response.json())
    } catch {
      setCacheStats(null)
    }
  }

  useEffect(() => {
    loadCacheStats()
  }, [])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, answerLoading])

  async function handleUpload(event) {
    const file = event.target.files?.[0]
    if (!file) return

    setErrorMessage('')
    setStatusMessage('')

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setErrorMessage('Please select a PDF file.')
      event.target.value = ''
      return
    }

    if (file.size === 0) {
      setErrorMessage('The selected PDF is empty.')
      event.target.value = ''
      return
    }

    if (file.size > 10 * 1024 * 1024) {
      setErrorMessage('The PDF must be 10 MB or smaller.')
      event.target.value = ''
      return
    }

    const formData = new FormData()
    formData.append('file', file)

    setUploadLoading(true)
    try {
      const response = await fetch(`${API_BASE_URL}/api/documents/upload`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(await readError(response))
      }

      const result = await response.json()
      setUploadedDocument({
        name: result.filename,
        pageCount: result.total_pages,
        chunkCount: result.total_chunks,
      })
      setMessages([])
      setStatusMessage(`${result.filename} uploaded successfully.`)
      await loadCacheStats()
    } catch (error) {
      setErrorMessage(error.message || 'The backend is unavailable.')
    } finally {
      setUploadLoading(false)
      event.target.value = ''
    }
  }

  async function handleSubmit(event) {
    event.preventDefault()
    const cleanedQuestion = question.trim()

    if (!cleanedQuestion || answerLoading) return
    if (!uploadedDocument) {
      setErrorMessage('Upload a PDF before asking a question.')
      return
    }

    setErrorMessage('')
    setMessages((current) => [
      ...current,
      { role: 'user', text: cleanedQuestion },
      { role: 'assistant', loading: true },
    ])
    setQuestion('')
    setAnswerLoading(true)

    try {
      const response = await fetch(`${API_BASE_URL}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: cleanedQuestion, top_k: 3 }),
      })

      if (!response.ok) {
        throw new Error(await readError(response))
      }

      const result = await response.json()
      setMessages((current) => {
        const withoutLoading = current.filter((message) => !message.loading)
        return [
          ...withoutLoading,
          {
            role: 'assistant',
            text: result.answer,
            sources: result.sources || [],
            cacheHit: Boolean(result.cache_hit),
            similarityScore: result.similarity_score,
          },
        ]
      })
      await loadCacheStats()
    } catch (error) {
      setMessages((current) => {
        const withoutLoading = current.filter((message) => !message.loading)
        return [
          ...withoutLoading,
          { role: 'assistant', text: 'Unable to contact the backend.', error: true },
        ]
      })
      setErrorMessage(error.message || 'The backend is unavailable.')
    } finally {
      setAnswerLoading(false)
    }
  }

  const cacheHitRate = cacheStats
    ? `${(cacheStats.cache_hit_rate * 100).toFixed(1)}%`
    : '—'

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <section className="brand">
          <div className="brand-mark" aria-hidden="true">S</div>
          <div>
            <p className="brand-name">Smart RAG</p>
            <p className="brand-subtitle">Semantic document search</p>
          </div>
        </section>

        <section className="sidebar-section">
          <div className="section-heading">
            <span>Document</span>
            {uploadedDocument && <span className="ready-dot">Ready</span>}
          </div>

          {uploadedDocument ? (
            <div className="document-card">
              <div className="document-icon">PDF</div>
              <div className="document-details">
                <strong title={uploadedDocument.name}>{uploadedDocument.name}</strong>
                <span>{uploadedDocument.pageCount} pages · {uploadedDocument.chunkCount} chunks</span>
              </div>
            </div>
          ) : (
            <p className="empty-sidebar">No PDF uploaded</p>
          )}

          <label className="upload-button">
            <input
              type="file"
              accept="application/pdf,.pdf"
              onChange={handleUpload}
              disabled={uploadLoading}
            />
            <span>{uploadLoading ? 'Uploading...' : 'Upload PDF'}</span>
          </label>
        </section>

        <section className="sidebar-section stats-section">
          <div className="section-heading">Cache statistics</div>
          <div className="stats-grid">
            <div className="stat"><strong>{cacheStats?.cache_hits ?? '—'}</strong><span>Hits</span></div>
            <div className="stat"><strong>{cacheStats?.cache_misses ?? '—'}</strong><span>Misses</span></div>
            <div className="stat"><strong>{cacheStats?.gemini_calls_made ?? '—'}</strong><span>Gemini calls</span></div>
            <div className="stat"><strong>{cacheHitRate}</strong><span>Hit rate</span></div>
          </div>
          <div className="redis-status">
            <span className={cacheStats?.redis_connected ? 'status-dot on' : 'status-dot'} />
            Redis {cacheStats ? (cacheStats.redis_connected ? 'connected' : 'offline') : 'checking'}
          </div>
        </section>
      </aside>

      <section className="chat-panel">
        <header className="chat-header">
          <div>
            <p className="chat-kicker">Document assistant</p>
            <h1>{uploadedDocument ? uploadedDocument.name : 'Upload a document'}</h1>
          </div>
        </header>

        <div className="chat-content">
          {statusMessage && <div className="status-message success">{statusMessage}</div>}
          {errorMessage && <div className="status-message error">{errorMessage}</div>}

          {messages.length === 0 ? (
            <div className="welcome-state">
              <div className="welcome-icon" aria-hidden="true">AI</div>
              <h2>{uploadedDocument ? 'Ask about your document' : 'Start with a PDF'}</h2>
              <p>
                {uploadedDocument
                  ? 'Questions are answered using retrieved passages from the uploaded PDF.'
                  : 'Upload a PDF in the sidebar to begin a document conversation.'}
              </p>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <article
                  key={`${message.role}-${index}`}
                  className={`message ${message.role}${message.error ? ' error-message' : ''}`}
                >
                  {message.loading ? (
                    <div className="loading-answer"><span /><span /><span /></div>
                  ) : (
                    <>
                      <p className="message-text">{message.text}</p>
                      {message.role === 'assistant' && !message.error && (
                        <div className="answer-meta">
                          <span className={message.cacheHit ? 'badge hit' : 'badge'}>
                            {message.cacheHit ? 'Cache hit' : 'Cache miss'}
                          </span>
                          {message.cacheHit && message.similarityScore !== null && (
                            <span className="score">
                              Similarity {(message.similarityScore * 100).toFixed(1)}%
                            </span>
                          )}
                        </div>
                      )}
                      {message.sources?.length > 0 && (
                        <div className="sources">
                          <strong>Sources</strong>
                          {message.sources.map((source, sourceIndex) => (
                            <div className="source-item" key={`${source.chunk_id}-${sourceIndex}`}>
                              <span>{source.filename}</span>
                              <span>Pages {source.page_numbers.join(', ')}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                  )}
                </article>
              ))}
              <div ref={chatEndRef} />
            </div>
          )}
        </div>

        <form className="question-form" onSubmit={handleSubmit}>
          <input
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder={uploadedDocument ? 'Ask a question about this PDF...' : 'Upload a PDF to begin'}
            disabled={!uploadedDocument || answerLoading}
          />
          <button
            type="submit"
            disabled={!uploadedDocument || answerLoading || !question.trim()}
            aria-label="Send question"
          >
            Send
          </button>
        </form>
      </section>
    </main>
  )
}

export default App
