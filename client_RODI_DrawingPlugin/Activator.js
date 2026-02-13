const path = require('path');
const PluginActivator = require('rodix_api').PluginActivator;
const Drawing_PluginProgramNodeService = require(path.join(__dirname, 'Drawing_PluginProgramNodeService'));

class Activator extends PluginActivator {
    constructor() {
        super();
    }

    start(context) {
        context.registerService('Drawing_PluginProgramNodeService', new Drawing_PluginProgramNodeService());
    }

    stop() {
    }
}

module.exports = Activator;
