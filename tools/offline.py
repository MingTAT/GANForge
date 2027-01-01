"""Build the same studio as a self-contained offline HTML file."""
import argparse
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]/'docs'


def inline_script(name):
    text = (DOCS/name).read_text(encoding='utf-8')
    if '</script' in text.lower():
        raise ValueError('Unexpected script terminator in '+name)
    return f'<script id="bundled-{Path(name).stem}">{text}</script>'


def build():
    html = (DOCS/'index.html').read_text(encoding='utf-8')
    css = (DOCS/'style.css').read_text(encoding='utf-8')
    html = re.sub(r'<link rel="stylesheet" href="style\.css[^"]*">',
                  lambda _: '<style>'+css+'</style>', html)
    scripts = r'<script src="([a-z]+\.js)[^"]*"></script>'
    core = set(re.findall(scripts,html))
    # Follow the same route manifest as the online app. Fail at build time
    # if a replay half, training resource or model was left out of the export.
    app = (DOCS/'app.js').read_text(encoding='utf-8')
    manifest = re.search(r'const dependencies\s*=\s*\{([^}]*)\}', app)
    if not manifest:
        raise ValueError('Missing app.js chapter dependencies')
    lazy = set(name+'.js' for name in re.findall(r"'([a-z]+)'", manifest[1]))
    absent = [name for name in sorted(core | lazy) if not (DOCS/name).is_file()]
    if absent:
        raise ValueError('Missing studio resources '+', '.join(absent))
    extra = '\n'.join(inline_script(name) for name in sorted(lazy-core))
    def replace(match):
        name = match[1]
        prefix = extra+'\n' if name=='app.js' else ''
        return prefix+inline_script(name)
    out = re.sub(scripts, replace, html)
    if '<script src=' in out or 'rel="stylesheet"' in out or 'bundled-app' not in out:
        raise ValueError('Check index.html for missing assets')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower()!='.html':
        parser.error('Choose a new .html filename')
    contents = build()
    with args.output.open('x',encoding='utf-8') as f:
        f.write(contents)
