const xmlrpc = require('xmlrpc');

class XMLRPC {
  constructor(url) {
    this.client = xmlrpc.createClient(url);
  }

  rpcGetStatus(cb) {
    this.client.methodCall('get_status', [], function (err, value) {
      if (cb) cb(err, value);
    });
  }

  rpcGetAllPoints(cb) {
    this.client.methodCall('get_all_points', [], function (err, value) {
      if (cb) cb(err, value);
    });
  }
}

module.exports = XMLRPC;