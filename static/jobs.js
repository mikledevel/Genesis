/* Постоянные задачи: повторное открытие диалога возобновляет проверку статуса. */
window.GenesisJobs = (() => {
  function attach(bubble, jobId) {
    const box = document.createElement('section'); box.className = 'job-status data-card';
    box.setAttribute('aria-label', 'Background job');
    const ru=(localStorage.getItem('genesis-report-language') || navigator.language).startsWith('ru');
    const tr=(r,e)=>ru?r:e;
    const status = document.createElement('p'); status.setAttribute('role', 'status'); status.textContent = tr('Проверяем состояние расчёта…','Loading job status…');
    const action = document.createElement('button'); action.type = 'button'; action.className = 'btn btn-secondary';
    action.textContent = tr('Отменить расчёт','Cancel job');
    box.append(status, action); bubble.append(box);
    let timer, stopped = false;
    const owner=currentUser?.id;
    const active=()=>box.isConnected && currentUser?.id===owner;
    const url = API + '/jobs/' + encodeURIComponent(jobId);
    async function poll() {
      if (!active() || stopped) return;
      clearTimeout(timer);
      try {
        const response = await apiFetch(url);
        if (!response.ok) throw new Error('Status unavailable');
        const job = await response.json();
        if (!active() || stopped) return;
        const terminal = ['succeeded', 'failed', 'cancelled'].includes(job.status);
        const stages={prep:'Проверяем временной ряд',select:'Сравниваем методы',eval:'Проверяем ошибку на прошлых периодах',fit:'Строим прогноз',save:'Сохраняем результат',register:'Сохраняем модель'};
        const detail = terminal ? '' : (ru && stages[job.progress?.id]) || job.progress?.detail || job.progress?.title || job.progress?.label;
        const names={pending:tr('В очереди','Queued'),running:tr('Расчёт выполняется','Running'),succeeded:tr('Готово','Completed'),failed:tr('Не удалось завершить расчёт','Failed'),cancelled:tr('Расчёт отменён','Cancelled')};
        status.textContent = (names[job.status] || job.status) + (detail ? ' · ' + detail : '');
        if (['succeeded', 'failed', 'cancelled'].includes(job.status)) {
          stopped = true; action.remove();
          const result = job.result;
          if(job.status==='failed' && job.error_detail){const reason=document.createElement('p');reason.textContent=job.error_detail.message;box.append(reason);}
          if (job.status === 'succeeded' && job.kind === 'forecast' && result?.data?.report_snapshot && window.GenesisReports && (job.contract_version !== 1 || Object.keys(job.exports || {}).length)) {
            GenesisReports.addDownloads(box, jobId);
          }
          if (result && (result.message || result.data || result.code || result.metrics)) {
            const output = document.createElement('div'); output.className = 'msg-col';
            const answer = document.createElement('div'); answer.className = 'bubble'; output.append(answer);
            const wrapper = document.createElement('div'); wrapper.append(output); box.append(wrapper);
            const trained = job.status === 'succeeded' && ['train','model_create'].includes(job.kind) && result.data?.model_id && result.data?.metrics;
            const message = trained ? 'The model is trained and saved in your registry.' : result.message || (job.status === 'succeeded' ? 'Job completed.' : 'The job needs your attention.');
            fillAiMsg(wrapper, message, result.data || result, { replay: true });
            output.querySelector('.msg-actions')?.remove();
          } else if (job.error) {
            const detail = document.createElement('p'); detail.textContent = job.error; box.append(detail);
          }
          return;
        }
        action.textContent = tr('Отменить расчёт','Cancel job'); action.disabled = false; action.onclick = cancel;
        timer = setTimeout(poll, 2000);
      } catch {
        status.textContent = tr('Не удалось проверить состояние. Расчёт может ещё выполняться.','Could not load job status. The job may still be running.');
        action.disabled = false; action.textContent = tr('Проверить ещё раз','Retry status'); action.onclick = poll;
      }
    }
    async function cancel() {
      if(!active())return;
      action.disabled = true; clearTimeout(timer);
      try {
        const response = await apiFetch(url, { method: 'DELETE' });
        if (!response.ok && response.status !== 409) throw new Error('Cancellation unavailable');
        await poll();
      } catch {
        status.textContent = tr('Не удалось отменить расчёт. Проверьте его состояние перед повтором.','Could not cancel the job. Check its status before retrying.');
        action.disabled = false; action.textContent = tr('Проверить ещё раз','Retry status'); action.onclick = poll;
      }
    }
    action.onclick = cancel;
    poll();
  }
  return { attach };
})();
