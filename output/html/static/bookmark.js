/* 单条本地书签：只记页面文件名，数据存浏览器 localStorage，不进仓库。 */
(function () {
  'use strict';

  var KEY = 'llm-bookmark';

  function read(storage) {
    try { return storage ? storage.getItem(KEY) : null; } catch (e) { return null; }
  }
  function write(storage, page) {
    try { if (storage) storage.setItem(KEY, page); } catch (e) {}
  }
  function remove(storage) {
    try { if (storage) storage.removeItem(KEY); } catch (e) {}
  }

  function mount(doc, storage, page) {
    if (!doc.querySelector('.content')) return null;
    var panel = doc.getElementById('anno-panel');
    if (!panel) return null;

    var button = doc.createElement('button');
    button.id = 'bookmark-toggle';
    button.type = 'button';

    function sync() {
      var saved = read(storage) === page;
      button.textContent = saved ? '★ 取消书签' : '☆ 设为书签';
      button.title = saved ? '取消本页书签' : '将本页设为唯一书签，替换原书签';
      button.setAttribute('aria-pressed', saved ? 'true' : 'false');
    }

    button.addEventListener('click', function () {
      if (read(storage) === page) remove(storage);
      else write(storage, page);
      sync();
    });

    sync();
    panel.insertBefore(button, panel.firstChild);
    return button;
  }

  function indexTarget(storage) {
    var page = read(storage);
    if (!/^ch[0-9A-Za-z_-]+\.html$/.test(page || '')) page = 'ch0_1_what_is_llm.html';
    return 'output/html/' + page;
  }

  var api = { mount: mount, indexTarget: indexTarget };
  if (typeof window !== 'undefined') window.LLMBookmark = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;

  if (typeof document !== 'undefined' && typeof location !== 'undefined') {
    var storage = null;
    try { storage = window.localStorage; } catch (e) {}
    var page = location.pathname.split('/').pop() || 'index.html';
    mount(document, storage, page);
  }
})();
