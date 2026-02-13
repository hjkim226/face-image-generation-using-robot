const XMLRPC = require('./interfaces/xmlrpc');  // 경로는 xmlrpc.js 위치에 맞게 수정

// 파이썬 XML-RPC 서버 주소로 변경
const SERVER_URL = 'http://127.0.0.1:8000/';

const client = new XMLRPC(SERVER_URL);

client.rpcGetStatus((err, value) => {
  if (err) {
    console.error('[get_status] ERROR:', err);
  } else {
    console.log('[get_status] RESPONSE:');
    console.log(value);
  }
});
