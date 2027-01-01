import { useEffect, useState } from 'react';
import { api } from './api';
import type { ConversationContext, ViewProps } from './context';
import { UnifiedSearchView, type SearchResponse } from './UnifiedSearchView';

export function ChatView({
  workspace: w,
  settings,
  perform,
  refresh,
  openDocument,
  conversation,
}: ViewProps & { conversation?: ConversationContext }) {
  const [message, setMessage] = useState('');
  const [initialConversation] = useState(conversation?.current);
  const [restoring, setRestoring] = useState(Boolean(initialConversation?.pending_snapshot_id));
  const [restored, setRestored] = useState<SearchResponse | null>(null);
  const [restoreError, setRestoreError] = useState('');
  useEffect(() => {
    if (!initialConversation?.pending_snapshot_id) return;
    const controller = new AbortController();
    const path = '/projects/' + w.project.id + '/conversations/' + initialConversation.id + '/retrieval';
    api<(SearchResponse & { question: string; stale?: false }) | { stale: true; question: string } | null>(
      path,
      { signal: controller.signal },
    )
      .then((value) => {
        if (controller.signal.aborted || !value) return;
        setMessage(value.question);
        if (value.stale) setRestoreError('上次检索已失效，请重新检索。');
        else setRestored(value);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setRestoreError(error.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setRestoring(false);
      });
    return () => controller.abort();
  }, [initialConversation, w.project.id]);
  if (restoring)
    return <div role="status" className="workspace-loading">正在加载对话…</div>;

  return (
    <>
      {restoreError && <div className="notice" role="status">{restoreError}</div>}
      <UnifiedSearchView
        conversation={conversation}
        restored={restored}
        workspace={w}
        perform={perform}
        openDocument={openDocument}
        query={message}
        onQueryChange={setMessage}
        modelConfigured={Boolean(settings?.answer_model_configured ?? settings?.model_configured)}
        onAnswerSaved={refresh}
      />
    </>
  );
}
