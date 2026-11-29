"""v150.40: native-looking accessible select controls after reset CSS."""
from pathlib import Path

from patchlib.webview_gui import compose_html

WEB = Path(__file__).resolve().parents[1] / 'web'


def test_dropdown_chevron_is_declared_after_base_background_that_overwrote_it():
    reset = (WEB/'ui-reset.css').read_text()
    app = (WEB/'tailwind.cdn.css').read_text()
    page = compose_html()
    assert 'appearance: none' in reset
    assert not any(line.strip().startswith('background-image:') for line in reset.splitlines())
    assert 'background: #0c1510;' in app
    assert app.index('background: #0c1510;') < app.index('v150.40 — visible dropdown affordance')
    assert page.index('background: #0c1510;') < page.index('v150.40 — visible dropdown affordance')
    assert 'background-image:' in app[app.index('v150.40 — visible dropdown affordance'):]
    assert 'viewBox=\'0 0 18 18\'' in app
    assert 'stroke=\'%2394f2c0\'' in app


def test_all_single_selects_show_visible_affordances_and_keep_native_listboxes():
    app = (WEB/'tailwind.cdn.css').read_text()
    style = app.split('v150.40 — visible dropdown affordance',1)[1]
    assert 'select:not([multiple]):not([size])' in style
    assert 'select[size="1"]' in style
    assert 'background-position: right 9px center, right center;' in style
    assert 'padding-right: 43px;' in style
    assert 'select option, body select optgroup' in style
    assert 'hover:not(:disabled)' in style
    assert ':focus' in style and ':disabled' in style


def test_existing_pt_and_dataset_split_pickers_unchanged():
    page = compose_html()
    for select_id in ('newPtSplit','split','mixSftHfSplitChoice','mixPpoHfSplitChoice','modelScope','modelSort','language'):
        assert f'<select id="{select_id}"' in page
    assert '<option value="__all__">すべてのSplit（既定）</option>' in page
