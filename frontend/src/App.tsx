import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  FlaskConical,
  LoaderCircle,
  Menu,
  MessageSquare,
  SquarePen,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
  AlertCircle,
  ExternalLink,
  PanelLeftClose,
  RefreshCw,
} from 'lucide-react';
import { api, formatDate, safeUrl } from './api';
import { Button, Field, Modal } from './components';
import type { DocumentSelection, ViewProps } from './context';
import type { Conversation, EvidenceSpan, Project, Settings, View, Workspace } from './types';
import { locateEvidence } from './evidenceLocation';
import { DocumentsView } from './KnowledgeViews';
import { ChatView } from './ResearchViews';

const primaryNavigation: { id: View; label: string; icon: typeof Search }[] = [
  { id: 'chat', label: '检索问答', icon: Search },
  { id: 'documents', label: '资料库', icon: BookOpen },
];

export default function App() {
  const [projects, setProjects] = useState<Project[]>([]);
  const linkedProject = useRef(new URLSearchParams(window.location.search).get('project'));
  const [selected, setSelected] = useState(() =>
    linkedProject.current ? '' : localStorage.getItem('research-agent-project') || '',
  );
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [conversationId, setConversationId] = useState(
    () => localStorage.getItem('conversation:' + selected) || '',
  );
  const [chatKey, setChatKey] = useState(0);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [view, setView] = useState<View>('chat');
  const [loading, setLoading] = useState(true);
  const [workspaceLoading, setWorkspaceLoading] = useState(false);
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState<{ text: string; error: boolean } | null>(null);
  const [projectModal, setProjectModal] = useState<'new' | 'edit' | null>(null);
  const [deletion, setDeletion] = useState<
    { kind: 'project'; title: string } | { kind: 'conversation'; title: string; id: string } | null
  >(null);
  const [documentSelection, setDocumentSelection] = useState<DocumentSelection | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [demoConfirm, setDemoConfirm] = useState(false);
  const perform = useCallback(async (key: string, task: () => Promise<unknown>, success?: string) => {
    setBusy(key);
    window.dispatchEvent(new Event('research-action'));
    try {
      await task();
      if (success) setNotice({ text: success, error: false });
      return true;
    } catch (error) {
      const text = error instanceof Error ? error.message : '操作未完成，请重试。';
      if (document.querySelector('dialog[open]'))
        window.dispatchEvent(new CustomEvent('research-error', { detail: text }));
      else setNotice({ text, error: true });
      return false;
    } finally {
      setBusy('');
    }
  }, []);

  const bootstrap = useCallback(async () => {
    setLoading(true);
    const requestedId = linkedProject.current;
    try {
      const [config, list] = await Promise.all([api<Settings>('/settings'), api<Project[]>('/projects')]);
      setSettings(config);
      setProjects(list);
      if (requestedId) {
        const requested = list.find((p) => p.id === requestedId && !p.archived);
        linkedProject.current = null;
        setSelected(requested?.id || list.find((p) => !p.archived)?.id || '');
        return;
      }
      const existing = list.find((p) => p.id === selectedRef.current);
      if (existing) {
        const data = await api<Workspace>(`/projects/${existing.id}/workspace`);
        if (selectedRef.current === existing.id) setWorkspace(data);
      } else setSelected(list.find((p) => !p.archived)?.id || '');
    } catch (error) {
      setSettings(null);
      setNotice({ text: error instanceof Error ? error.message : '连接未完成', error: true });
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  const refresh = useCallback(async () => {
    const id = selectedRef.current;
    if (!id) return;
    const data = await api<Workspace>(`/projects/${id}/workspace`);
    if (id === selectedRef.current) {
      setWorkspace(data);
      setProjects((prev) => prev.map((p) => (p.id === id ? data.project : p)));
    }
  }, []);

  useEffect(() => {
    setWorkspace(null);
    setDocumentSelection(null);
    setConversationId(localStorage.getItem('conversation:' + selected) || '');
    if (!selected) return;
    localStorage.setItem('research-agent-project', selected);
    const url = new URL(window.location.href);
    if (url.searchParams.has('project') && url.searchParams.get('project') !== selected) {
      url.searchParams.set('project', selected);
      window.history.replaceState(window.history.state, '', url);
    }
    const controller = new AbortController();
    setWorkspaceLoading(true);
    api<Workspace>(`/projects/${selected}/workspace`, { signal: controller.signal })
      .then(setWorkspace)
      .catch((error) => {
        if (!controller.signal.aborted) setNotice({ text: error.message, error: true });
      })
      .finally(() => {
        if (!controller.signal.aborted) setWorkspaceLoading(false);
      });
    return () => controller.abort();
  }, [selected]);

  useEffect(() => {
    if (!notice || notice.error) return;
    const timer = window.setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(timer);
  }, [notice]);

  function navigate(next: View) {
    if (next === view) {
      setSidebarOpen(false);
      return;
    }
    setView(next);
    setSidebarOpen(false);
    window.scrollTo({ top: 0, behavior: 'instant' });
  }
  function openDocument(id: string, quote?: string, locator?: string, span?: EvidenceSpan) {
    const doc = workspace?.documents.find((d) => d.id === id);
    if (doc) setDocumentSelection({ document: doc, quote, locator, span });
    else setNotice({ text: '引用关联的资料当前不可用，请刷新课题后重试。', error: true });
  }
  const conversations = [...(workspace?.conversations ?? [])].sort((a, b) =>
    b.updated_at.localeCompare(a.updated_at),
  );
  const hasLegacy = workspace?.messages.some((message) => !message.conversation_id);
  const legacy = conversationId === 'legacy' && Boolean(hasLegacy);
  const current = legacy
    ? undefined
    : (conversations.find((item) => item.id === conversationId) ?? conversations[0]);
  const activeId = legacy ? 'legacy' : current?.id;
  const conversationItems = conversations.map((item) => ({ id: item.id, title: item.title || '新对话' }));
  if (hasLegacy) conversationItems.push({ id: 'legacy', title: '原有对话' });

  function rememberConversation(id: string) {
    localStorage.setItem('conversation:' + selected, id);
    setConversationId(id);
  }

  function openConversation(id: string) {
    if (id !== activeId) setChatKey((key) => key + 1);
    rememberConversation(id);
    setNotice(null);
    navigate('chat');
  }

  async function confirmDeletion() {
    if (!deletion || !workspace || busy || workspace.project.id !== selected) return;
    const base = '/projects/' + selected;
    const success = await perform(
      'delete',
      async () => {
        if (deletion.kind === 'project') {
          await api(base, { method: 'DELETE' });
          const remaining = projects.filter((project) => project.id !== selected);
          const next = remaining.find((project) => !project.archived);
          setProjects(remaining);
          localStorage.removeItem('conversation:' + selected);
          localStorage.removeItem('research-agent-project');
          if (!next) {
            const url = new URL(window.location.href);
            url.searchParams.delete('project');
            window.history.replaceState(window.history.state, '', url);
          }
          setWorkspace(null);
          setSelected(next?.id || '');
          navigate('chat');
          return;
        }
        const { id } = deletion;
        await api(base + '/conversations/' + id, { method: 'DELETE' });
        setWorkspace({
          ...workspace,
          conversations: conversations.filter((item) => item.id !== id),
          messages: workspace.messages.filter((message) => (message.conversation_id || 'legacy') !== id),
        });
        if (id === activeId || (id === 'legacy' && !current)) {
          const next = conversationItems.find((item) => item.id !== id);
          if (next) rememberConversation(next.id);
          else {
            localStorage.removeItem('conversation:' + selected);
            setConversationId('');
          }
          setChatKey((key) => key + 1);
        }
      },
      deletion.kind === 'project' ? '课题已删除' : '对话已删除',
    );
    if (success) setDeletion(null);
  }

  function updateConversation(item: Conversation) {
    setWorkspace((previous) => {
      if (!previous || previous.project.id !== item.project_id) return previous;
      const others = (previous.conversations ?? []).filter((row) => row.id !== item.id);
      return { ...previous, conversations: [item, ...others] };
    });
  }

  async function createConversation(explicit: boolean) {
    const item = await api<Conversation>('/projects/' + selected + '/conversations', { method: 'POST' });
    if (selectedRef.current !== selected) throw new Error('课题已切换，请在当前课题重新提问。');
    updateConversation(item);
    if (explicit) openConversation(item.id);
    else rememberConversation(item.id);
    return item.id;
  }

  async function ensureConversationId() {
    if (current) return current.id;
    if (legacy || !workspace?.conversations) return undefined;
    return createConversation(false);
  }

  const props: ViewProps | null =
    workspace && workspace.project.id === selected
      ? {
          workspace,
          settings,
          busy,
          perform,
          refresh,
          navigate,
          openDocument,
        }
      : null;

  async function loadDemo() {
    const success = await perform(
      'demo',
      async () => {
        const result = await api<{ project_id: string; sample_project_ids?: string[] }>('/demo', { method: 'POST' });
        setProjects(await api<Project[]>('/projects'));
        setSelected(result.sample_project_ids?.[0] || result.project_id);
        setView('chat');
      },
      '教学示例已载入',
    );
    if (success) setDemoConfirm(false);
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        跳到主要内容
      </a>
      {sidebarOpen && (
        <button className="sidebar-scrim" aria-label="关闭导航" onClick={() => setSidebarOpen(false)} />
      )}
      <aside
        id="workspace-navigation"
        className={`sidebar ${sidebarOpen ? 'is-open' : ''}`}
        aria-label="工作台导航"
      >
        <a
          href="#"
          className="brand"
          onClick={(e) => {
            e.preventDefault();
            navigate('chat');
          }}
        >
          <span className="brand-mark">
            <Search size={18} />
          </span>
          <span>知序</span>
          {workspace?.project.demo && <span className="demo-banner">教学示例</span>}
        </a>
        <button
          className="mobile-close icon-button"
          aria-label="收起导航"
          onClick={() => setSidebarOpen(false)}
        >
          <PanelLeftClose size={20} />
        </button>
        <div className="project-switch">
          <div className="project-select-row">
            <select
              aria-label="选择课题"
              value={selected}
              onChange={(e) => {
                const nextProject = e.target.value;
                if (nextProject === 'load-sample-projects') {
                  e.currentTarget.value = selected;
                  setDemoConfirm(true);
                  return;
                }
                if (nextProject === selected) return;
                setSelected(nextProject);
                setSidebarOpen(false);
              }}
            >
              <option value="">选择或创建课题</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.archived ? '已归档 · ' : ''}
                  {p.title}
                </option>
              ))}
              {!loading && settings && <option value="load-sample-projects">载入示例课题…</option>}
            </select>
            <ChevronDown size={14} />
          </div>
          <div className="project-actions">
            <button className="new-project" onClick={() => setProjectModal('new')}>
              <Plus size={14} />
              新建课题
            </button>
            {props && (
              <>
                <button
                  className="icon-button"
                  aria-label="编辑课题"
                  title="编辑课题"
                  onClick={() => setProjectModal('edit')}
                >
                  <Pencil size={15} />
                </button>
                <button
                  className="icon-button delete-action"
                  aria-label="删除课题"
                  title="删除课题"
                  disabled={Boolean(busy)}
                  onClick={() => setDeletion({ kind: 'project', title: props.workspace.project.title })}
                >
                  <Trash2 size={15} />
                </button>
              </>
            )}
          </div>
        </div>
        <nav aria-label="主要功能">
          {primaryNavigation.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${view === item.id ? 'active' : ''}`}
              aria-label={item.label}
              aria-current={view === item.id ? 'page' : undefined}
              onClick={() => navigate(item.id)}
            >
              <item.icon size={18} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        {props && (
          <section className="conversation-list" aria-label="课题对话">
            <button
              type="button"
              className="new-conversation"
              disabled={Boolean(busy)}
              onClick={() => void perform('conversation', () => createConversation(true))}
            >
              <SquarePen size={16} /> 新建对话
            </button>
            <div className="conversation-items">
              {conversationItems.map((item) => (
                <div key={item.id} className="conversation-row">
                  <button
                    type="button"
                    className="conversation-item"
                    title={item.title}
                    aria-current={view === 'chat' && activeId === item.id ? 'page' : undefined}
                    disabled={Boolean(busy)}
                    onClick={() => openConversation(item.id)}
                  >
                    <MessageSquare size={15} />
                    <span>{item.title}</span>
                  </button>
                  <button
                    type="button"
                    className="icon-button delete-action"
                    aria-label={`删除对话「${item.title}」`}
                    title="删除对话"
                    disabled={Boolean(busy)}
                    onClick={() => setDeletion({ kind: 'conversation', ...item })}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}
        <div className="sidebar-bottom">
          {!settings && <div className="local-status">等待连接服务</div>}
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            aria-label="打开导航"
            aria-controls="workspace-navigation"
            aria-expanded={sidebarOpen}
            onClick={() => setSidebarOpen(true)}
          >
            <Menu size={20} />
          </button>
          {workspace && (
            <div className="topbar-project" title={workspace.project.title}>
              {workspace.project.demo && <span className="demo-banner">教学示例工作区</span>}
              <span>{workspace.project.title}</span>
            </div>
          )}
        </header>
        <main id="main-content" className={view === 'chat' ? 'chat-main' : undefined} tabIndex={-1}>
          {notice && (
            <div
              className={`notice ${notice.error ? 'error' : 'success'}`}
              role={notice.error ? 'alert' : 'status'}
            >
              {notice.error ? <AlertCircle size={18} /> : <CheckCircle2 size={18} />}
              <span>{notice.text}</span>
              <button className="icon-button" aria-label="关闭通知" onClick={() => setNotice(null)}>
                <X size={16} />
              </button>
            </div>
          )}
          {loading || workspaceLoading ? (
            <div className="workspace-loading" role="status">
              <LoaderCircle className="spin" size={28} />
              <span>正在加载…</span>
            </div>
          ) : !props ? (
            <Welcome
              connected={Boolean(settings)}
              create={() => setProjectModal('new')}
              demo={() => setDemoConfirm(true)}
              retry={() => void bootstrap()}
            />
          ) : (
            <>
              {view === 'documents' && <DocumentsView {...props} />}
              {view === 'chat' && (
                <div className="chat-content" inert={busy === 'conversation'}>
                  <ChatView
                    key={selected + ':' + chatKey}
                    {...props}
                    workspace={{
                      ...props.workspace,
                      messages: props.workspace.messages.filter((message) =>
                        current ? message.conversation_id === current.id : !message.conversation_id,
                      ),
                    }}
                    conversation={{
                      current,
                      legacy,
                      ensureId: ensureConversationId,
                      onRetrieved: updateConversation,
                    }}
                  />
                </div>
              )}
            </>
          )}
        </main>
      </div>
      {projectModal && (
        <ProjectForm
          project={projectModal === 'edit' ? workspace?.project : undefined}
          busy={busy === 'project'}
          onClose={() => setProjectModal(null)}
          onSubmit={async (body) => {
            const ok = await perform(
              'project',
              async () => {
                const p = await api<Project>(
                  projectModal === 'edit' ? `/projects/${selected}` : '/projects',
                  { method: projectModal === 'edit' ? 'PATCH' : 'POST', body },
                );
                setProjects(await api<Project[]>('/projects'));
                setSelected(p.id);
                if (p.id === selectedRef.current) await refresh();
                if (projectModal === 'new') setView('documents');
              },
              projectModal === 'edit' ? '课题已更新' : '课题已创建',
            );
            if (ok) setProjectModal(null);
          }}
        />
      )}
      {deletion && (
        <Modal
          title={deletion.kind === 'project' ? '删除课题？' : '删除对话？'}
          onClose={() => !busy && setDeletion(null)}
        >
          <div className="delete-confirm">
            <strong>{deletion.title}</strong>
            <p>
              {deletion.kind === 'project'
                ? '课题内的所有对话、资料和索引都将永久删除，无法撤销。'
                : '这段对话的消息和检索记录将永久删除。课题资料和其他对话会保留。'}
            </p>
            <div className="delete-actions">
              <Button variant="secondary" disabled={Boolean(busy)} onClick={() => setDeletion(null)}>
                取消
              </Button>
              <Button variant="danger" loading={busy === 'delete'} onClick={() => void confirmDeletion()}>
                {deletion.kind === 'project' ? '确认删除课题' : '确认删除对话'}
              </Button>
            </div>
          </div>
        </Modal>
      )}
      {demoConfirm && (
        <Modal
          title="载入教学示例"
          subtitle="示例包括公开资料整理和虚构教学材料，会与已有课题分开保存。"
          onClose={() => setDemoConfirm(false)}
        >
          <div className="modal-body">
            <div className="title-actions">
              <Button variant="secondary" onClick={() => setDemoConfirm(false)}>
                返回
              </Button>
              <Button loading={busy === 'demo'} onClick={() => void loadDemo()}>
                <FlaskConical size={16} />
                确认载入示例
              </Button>
            </div>
          </div>
        </Modal>
      )}
      {documentSelection && (
        <DocumentReader selection={documentSelection} onClose={() => setDocumentSelection(null)} />
      )}
    </div>
  );
}

function Welcome({
  connected,
  create,
  demo,
  retry,
}: {
  connected: boolean;
  create: () => void;
  demo: () => void;
  retry: () => void;
}) {
  return (
    <div className="welcome">
      <h1>论文检索与问答</h1>
      <div className="welcome-actions">
        <Button onClick={create} disabled={!connected}>
          <Plus size={17} />
          创建第一个课题
        </Button>
        <Button variant="secondary" onClick={demo} disabled={!connected}>
          <FlaskConical size={16} />
          载入教学示例
        </Button>
        {!connected && (
          <Button variant="secondary" onClick={retry}>
            <RefreshCw size={16} />
            重新连接
          </Button>
        )}
      </div>
    </div>
  );
}

function ProjectForm({
  project,
  busy,
  onClose,
  onSubmit,
}: {
  project?: Project;
  busy: boolean;
  onClose: () => void;
  onSubmit: (body: { title: string; question: string; scope: string }) => Promise<void>;
}) {
  const [title, setTitle] = useState(project?.title || '');
  const [question, setQuestion] = useState(project?.question || '');
  const [scope, setScope] = useState(project?.scope || '');
  return (
    <Modal title={project ? '编辑课题' : '创建研究课题'} onClose={onClose}>
      <form
        className="modal-body form-stack"
        onSubmit={(e) => {
          e.preventDefault();
          void onSubmit({ title: title.trim(), question: question.trim(), scope: scope.trim() });
        }}
      >
        <Field label="课题名称">
          <input
            autoFocus
            required
            maxLength={160}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="例如：小模型的工具调用能力研究"
          />
        </Field>
        <Field label="核心研究问题">
          <textarea required rows={4} value={question} onChange={(e) => setQuestion(e.target.value)} />
        </Field>
        <Field label="研究范围（可选）">
          <textarea
            rows={3}
            value={scope}
            onChange={(e) => setScope(e.target.value)}
            placeholder="研究对象、时间范围、对比方法"
          />
        </Field>
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            取消
          </Button>
          <Button type="submit" disabled={!title.trim() || !question.trim()} loading={busy}>
            {project ? '保存课题' : '创建课题'}
          </Button>
        </div>
      </form>
    </Modal>
  );
}

function DocumentReader({
  selection: { document: doc, quote, locator, span },
  onClose,
}: {
  selection: DocumentSelection;
  onClose: () => void;
}) {
  const mark = useRef<HTMLElement>(null);
  const { index, warning } = locateEvidence(doc.content, quote || '', locator, span);
  useEffect(() => {
    const timer = setTimeout(
      () => mark.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
      150,
    );
    return () => clearTimeout(timer);
  }, []);
  return (
    <Modal
      wide
      title={doc.title}
      subtitle={`${doc.kind === 'abstract' ? '论文摘要 · 不代表已读取全文' : doc.kind.toUpperCase()} · ${doc.content.length.toLocaleString()} 字符 · ${formatDate(doc.created_at)}`}
      onClose={onClose}
    >
      <div className="reader-meta">
        <span>
          {doc.authors?.join('、') || '未标注作者'}
          {doc.year ? ` · ${doc.year}` : ''}
        </span>
        {safeUrl(doc.url) && (
          <a className="text-button" href={safeUrl(doc.url)} target="_blank" rel="noopener noreferrer">
            打开来源
            <ExternalLink size={14} />
          </a>
        )}
      </div>
      {quote && (
        <div className="quote-location">
          <Search size={15} />
          <span>
            证据定位：{locator || '已保存原文'}
            {warning && ` · ${warning}`}
          </span>
        </div>
      )}
      {quote && index < 0 && <blockquote className="quote-fallback">{quote}</blockquote>}
      <article className="document-content">
        {index >= 0 && quote ? (
          <>
            {doc.content.slice(0, index)}
            <mark ref={mark}>{quote}</mark>
            {doc.content.slice(index + quote.length)}
          </>
        ) : (
          doc.content
        )}
      </article>
    </Modal>
  );
}
