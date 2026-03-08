/* ═══════════════════════════════════════════════
   The Actual How Are You ;) — Main JS
   ═══════════════════════════════════════════════ */

// ── Disable browser back navigation ──────────────
(function () {
  history.pushState(null, '', location.href);
  window.addEventListener('popstate', function () {
    history.pushState(null, '', location.href);
  });
})();

// ── Validate question forms (all questions answered) ──
function validateQuestions(formId, totalQuestions) {
  const form = document.getElementById(formId);
  if (!form) return;

  form.addEventListener('submit', function (e) {
    let allAnswered = true;
    for (let i = 1; i <= totalQuestions; i++) {
      const radios = form.querySelectorAll(`input[name="q${i}"]`);
      const checked = Array.from(radios).some(r => r.checked);
      if (!checked) {
        allAnswered = false;
        // Highlight unanswered block
        const block = form.querySelector(`[data-q="${i}"]`);
        if (block) {
          block.style.borderColor = 'var(--rose)';
          block.style.background  = 'rgba(201,137,122,.07)';
        }
      } else {
        const block = form.querySelector(`[data-q="${i}"]`);
        if (block) {
          block.style.borderColor = '';
          block.style.background  = '';
        }
      }
    }

    if (!allAnswered) {
      e.preventDefault();
      const errBox = document.getElementById('question-error');
      if (errBox) {
        errBox.style.display = 'block';
        errBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  });

  // Remove highlight on selection
  form.querySelectorAll('input[type="radio"]').forEach(radio => {
    radio.addEventListener('change', function () {
      const block = this.closest('[data-q]');
      if (block) {
        block.style.borderColor = '';
        block.style.background  = '';
      }
      const errBox = document.getElementById('question-error');
      if (errBox) errBox.style.display = 'none';
    });
  });
}

// ── Animate scale labels on hover ────────────────
document.addEventListener('DOMContentLoaded', function () {
  // Staggered card sections
  document.querySelectorAll('.question-block').forEach((el, i) => {
    el.style.animationDelay = `${i * 0.08}s`;
    el.style.animation = 'fadeUp .5s cubic-bezier(.4,0,.2,1) both';
  });

  // Validate question forms
  validateQuestions('form-normal', 5);
  validateQuestions('form-anxiety', 5);
  validateQuestions('form-depression', 5);
});
