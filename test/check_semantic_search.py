"""HTTP integration smoke test against the running, local semantic search server."""
import argparse
import base64
import json
import sys
import urllib.error
import urllib.request


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    base = f'http://127.0.0.1:{args.port}'

    def get(path):
        return urllib.request.urlopen(base + path, timeout=300).read()

    def query(**payload):
        req = urllib.request.Request(base + '/api/search', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        return json.load(urllib.request.urlopen(req, timeout=300))

    status = json.loads(get('/api/status'))
    assert b'/api/search' in get('/')
    colored = query(weights={'visual': 0, 'color': 100}, palette=['#627a60', '#c7ab7b'], count=3)
    assert colored['count'] == 3 and colored['candidates'] <= 300
    print(f"Color only: {colored['seconds']:.2f}s", flush=True)
    photo = get(colored['results'][0]['image_url'])
    assert photo[:2] == b'\xff\xd8'
    image = base64.b64encode(photo).decode()
    for model in status['models']:
        for mode, inputs in (('text', {'text': 'a painting of a landscape with trees'}),
                             ('image', {'image': image}),
                             ('combined', {'text': 'a warm landscape', 'image': image})):
            result = query(model=model, count=3, weights={'visual': 100}, **inputs)
            assert result['count'] == 3 and all(-1 <= x['cosine'] <= 1 for x in result['results'])
            assert result['results'][0]['score'] >= result['results'][-1]['score']
            print(f"{model} {mode}: {result['seconds']:.2f}s | {result['results'][0]['image_id']}", flush=True)
    both = query(model='mobileclip2', image=image, weights={'visual': 60, 'color': 40},
                 image_type='painting', count=4)
    assert both['count'] == 4 and all(x['image_type'] == 'painting' and x['wasserstein'] is not None for x in both['results'])
    print(f"Visual + color, painting filter: {both['seconds']:.2f}s", flush=True)
    if not status['models']['mobileclip2']['emotion']:
        try:
            query(model='mobileclip2', weights={'visual': 0, 'emotion': 100}, emotion='awe')
        except urllib.error.HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError('Untrained emotion head accepted')
    print('All HTTP integration checks passed.', flush=True)


if __name__ == '__main__':
    main()
