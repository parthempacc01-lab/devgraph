import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = {
  stages: [
    { duration: '10s', target: 10 },
    { duration: '20s', target: 25 },
    { duration: '10s', target: 0 },
  ],
  thresholds: {
    http_req_duration: ['p(95)<100'],
    http_req_failed: ['rate<0.01'],
  },
};

const QUERIES = [
  'Where is parse_token defined and how does it validate signatures?',
  'What breaks if I change verify_user?',
  'Why was rate limiting changed recently?',
  'How does process_checkout interact with finalize_invoice?',
  'Where is calculate_tax implemented?',
];

export default function () {
  const query = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const payload = JSON.stringify({ query: query, repo_id: 'default' });
  const params = { headers: { 'Content-Type': 'application/json' } };

  const res = http.post('http://127.0.0.1:8000/query', payload, params);
  check(res, {
    'status is 200': (r) => r.status === 200,
    'has verified citations': (r) => r.json('all_citations_verified') === true,
  });
  sleep(0.1);
}
