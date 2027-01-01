import { useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  ExternalLink,
  FilePlus2,
  FileText,
  Filter,
  Link,
  Plus,
  Search,
  Upload,
  X,
} from 'lucide-react';
import { api, formatDate, safeUrl, upload } from './api';
import { Badge, Button, EmptyState, Field, Modal, SectionTitle } from './components';
import type { ViewProps } from './context';
import type { Document, Paper } from './types';

const kinds: Record<string, string> = {
  pdf: 'PDF',
  docx: 'Word',
  web: '网页',
  abstract: '论文摘要',
  text: '文本',
};
export function DocumentsView(props: ViewProps) {
  const { workspace: w, openDocument } = props;
  const [query, setQuery] = useState('');
  const [kind, setKind] = useState('all');
  const [importMode, setImportMode] = useState<'file' | 'text' | 'url' | 'search' | null>(null);
  const docs = w.documents.filter(
    (d) =>
      (kind === 'all' || d.kind === kind) &&
      `${d.title} ${d.authors?.join(' ')} ${d.content}`
        .toLocaleLowerCase()
        .includes(query.toLocaleLowerCase()),
  );
  return (
    <>
      <SectionTitle
        title="资料库"
        actions={
          <>
            <Button variant="secondary" onClick={() => setImportMode('search')}>
              <Search size={16} />
              检索论文
            </Button>
            <Button onClick={() => setImportMode('file')}>
              <Plus size={16} />
              导入资料
            </Button>
          </>
        }
      />
      <section className="panel">
        <div className="toolbar">
          <div className="search-input">
            <Search size={17} />
            <input
              aria-label="筛选资料"
              placeholder="搜索标题、作者或正文…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button aria-label="清除搜索" onClick={() => setQuery('')}>
                <X size={15} />
              </button>
            )}
          </div>
          <label className="filter-select">
            <Filter size={15} />
            <select aria-label="资料类型" value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="all">全部类型</option>
              {Object.entries(kinds).map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
            <ChevronDown size={13} />
          </label>
          <span className="count-label">{docs.length} 份资料</span>
        </div>
        {docs.length ? (
          <div className="document-list">
            {[...docs].reverse().map((doc) => (
              <button className="document-row" key={doc.id} onClick={() => openDocument(doc.id)}>
                <span className={`file-icon ${doc.kind}`}>
                  <FileText size={22} />
                </span>
                <span className="row-main">
                  <strong>{doc.title}</strong>
                  <small>
                    {[doc.authors?.slice(0, 3).join('、'), doc.year].filter(Boolean).join(' · ')}
                    <span className="row-description">{doc.content.replace(/\s+/g, ' ').slice(0, 110)}</span>
                  </small>
                </span>
                <span className="row-end">
                  <Badge tone={doc.kind === 'abstract' ? 'amber' : 'neutral'}>
                    {kinds[doc.kind] || doc.kind}
                  </Badge>
                  <small>{formatDate(doc.created_at)}</small>
                </span>
                <ArrowRight className="row-arrow" size={16} />
              </button>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={<BookOpen size={30} />}
            title={query || kind !== 'all' ? '没有匹配的资料' : '暂无资料'}
            description={
              query || kind !== 'all' ? '调整关键词或资料类型。' : '可导入 PDF、Word、Markdown、TXT 或网页。'
            }
            action={
              !query && kind === 'all' ? (
                <Button variant="secondary" onClick={() => setImportMode('text')}>
                  <FilePlus2 size={16} />
                  粘贴一段文本
                </Button>
              ) : undefined
            }
          />
        )}
      </section>
      {importMode && <ImportModal {...props} initialMode={importMode} onClose={() => setImportMode(null)} />}
    </>
  );
}

function ImportModal({
  workspace: w,
  busy,
  perform,
  refresh,
  initialMode,
  onClose,
}: ViewProps & { initialMode: 'file' | 'text' | 'url' | 'search'; onClose: () => void }) {
  const [mode, setMode] = useState(initialMode);
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [url, setUrl] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [search, setSearch] = useState(w.project.question);
  const [results, setResults] = useState<Paper[] | null>(null);
  const [provider, setProvider] = useState('');
  const [saved, setSaved] = useState<Set<string>>(new Set());
  const prefix = `/projects/${w.project.id}`;
  async function submit() {
    const ok = await perform(
      'import',
      async () => {
        if (mode === 'file') {
          if (!file) throw new Error('请先选择要上传的文件。');
          await upload<Document>(`${prefix}/documents/upload`, file);
        }
        if (mode === 'text')
          await api(`${prefix}/documents`, {
            method: 'POST',
            body: { title: title.trim(), content: content.trim(), kind: 'text' },
          });
        if (mode === 'url')
          await api(`${prefix}/documents/import`, { method: 'POST', body: { url: url.trim() } });
        await refresh();
      },
      '资料已保存到当前课题',
    );
    if (ok) onClose();
  }
  return (
    <Modal wide={mode === 'search'} title="导入资料" onClose={onClose}>
      <div className="import-tabs" role="tablist" aria-label="导入方式">
        {[
          { id: 'file', label: '文件上传', icon: Upload },
          { id: 'text', label: '粘贴文本', icon: FileText },
          { id: 'url', label: '网页链接', icon: Link },
          { id: 'search', label: '论文检索', icon: Search },
        ].map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={mode === t.id}
            className={mode === t.id ? 'selected' : ''}
            onClick={() => setMode(t.id as typeof mode)}
          >
            <t.icon size={16} />
            {t.label}
          </button>
        ))}
      </div>
      {mode === 'search' ? (
        <div className="modal-body">
          <form
            className="paper-search"
            onSubmit={(e) => {
              e.preventDefault();
              void perform('paper-search', async () => {
                const response = await api<{ results: Paper[]; provider: string }>(`${prefix}/search`, {
                  method: 'POST',
                  body: { query: search.trim(), limit: 8 },
                });
                setResults(response.results);
                setProvider(response.provider);
              });
            }}
          >
            <input
              aria-label="论文搜索关键词"
              required
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="研究主题、论文标题或关键词"
            />
            <Button type="submit" loading={busy === 'paper-search'} disabled={!search.trim()}>
              <Search size={16} />
              搜索
            </Button>
          </form>
          <p className="small muted">仅保存论文摘要。</p>
          {results === null ? null : results.length === 0 ? (
            <EmptyState
              icon={<Search size={28} />}
              title="本次未找到论文"
              description="尝试缩短关键词或使用英文主题词。"
            />
          ) : (
            <>
              <div className="search-result-meta">
                检索来源：{provider || '服务端论文检索'} · {results.length} 个结果
              </div>
              <div className="paper-results">
                {results.map((paper, i) => {
                  const key = paper.url || `${paper.title}-${i}`;
                  return (
                    <article className="paper-card" key={key}>
                      <div className="paper-top">
                        <Badge tone="amber">摘要</Badge>
                        <small>{paper.year || '年份未标注'}</small>
                      </div>
                      <h3>{paper.title}</h3>
                      <p className="paper-authors">{paper.authors?.join('、') || '作者未标注'}</p>
                      <p className="paper-abstract">
                        {paper.abstract || '当前来源未提供摘要，可打开原始来源查看。'}
                      </p>
                      <div className="paper-footer">
                        {safeUrl(paper.url) ? (
                          <a
                            className="text-button"
                            href={safeUrl(paper.url)}
                            target="_blank"
                            rel="noopener noreferrer"
                          >
                            原始来源
                            <ExternalLink size={13} />
                          </a>
                        ) : (
                          <span />
                        )}
                        <Button
                          variant="secondary"
                          disabled={saved.has(key) || !paper.abstract}
                          loading={busy === `paper-${i}`}
                          onClick={() =>
                            void perform(
                              `paper-${i}`,
                              async () => {
                                await api(`${prefix}/documents`, {
                                  method: 'POST',
                                  body: {
                                    title: paper.title,
                                    content: paper.abstract,
                                    url: paper.url,
                                    authors: paper.authors,
                                    year: paper.year ?? undefined,
                                    kind: 'abstract',
                                  },
                                });
                                setSaved((prev) => new Set([...prev, key]));
                                await refresh();
                              },
                              '论文摘要已保存',
                            )
                          }
                        >
                          {saved.has(key) ? (
                            <>
                              <Check size={14} />
                              已保存
                            </>
                          ) : (
                            <>
                              <Plus size={14} />
                              保存摘要
                            </>
                          )}
                        </Button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </>
          )}
        </div>
      ) : (
        <form
          className="modal-body form-stack"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          {mode === 'file' && (
            <>
              <label className={`upload-zone ${file ? 'has-file' : ''}`}>
                <input
                  aria-label="上传研究资料"
                  type="file"
                  accept=".pdf,.docx,.txt,.md,.markdown"
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                />
                <span className="upload-icon">
                  <Upload size={28} />
                </span>
                <strong>{file ? file.name : '选择文件'}</strong>
                <span>
                  {file ? `${(file.size / 1024).toFixed(1)} KB · 点击更换文件` : 'PDF、Word、TXT 或 Markdown'}
                </span>
              </label>
              <p className="small muted">文件上限 10 MB。扫描版 PDF 请先识别文字。</p>
            </>
          )}
          {mode === 'text' && (
            <>
              <Field label="资料标题">
                <input required value={title} onChange={(e) => setTitle(e.target.value)} />
              </Field>
              <Field label="原始文本">
                <textarea
                  required
                  rows={10}
                  value={content}
                  onChange={(e) => setContent(e.target.value)}
                  placeholder="粘贴正文或笔记"
                />
              </Field>
            </>
          )}
          {mode === 'url' && (
            <>
              <Field label="网页地址">
                <input
                  type="url"
                  required
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://…"
                />
              </Field>
              <div className="info-box">
                <Link size={18} />
                <p>仅支持公开网页。需要登录的内容可用「粘贴文本」导入。</p>
              </div>
            </>
          )}
          <div className="form-actions">
            <Button variant="secondary" onClick={onClose}>
              取消
            </Button>
            <Button
              type="submit"
              loading={busy === 'import'}
              disabled={
                mode === 'file' ? !file : mode === 'text' ? !title.trim() || !content.trim() : !url.trim()
              }
            >
              <Plus size={15} />
              保存到资料库
            </Button>
          </div>
        </form>
      )}
    </Modal>
  );
}
