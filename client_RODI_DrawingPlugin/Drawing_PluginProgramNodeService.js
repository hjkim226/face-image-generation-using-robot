const path = require('path');
const ProgramNodeService = require('rodix_api').ProgramNodeService;
const Drawing_PluginProgramNodeContribution = require(path.join(__dirname, 'Drawing_PluginProgramNodeContribution'));

class Drawing_PluginProgramNodeService extends ProgramNodeService{
    constructor(){
        super();
    }

    getIcon() {
        return path.join(__dirname, "htmlStore/resource/ico-rodi-x.png");
    }

    getTitle(){
        return 'Drawing_Plugin';
    }

    getHTML(){
        return path.join(__dirname, "htmlStore/Drawing_PluginProgramNode.html");
    }

    isDeprecated(){
        return false;
    }

    isChildrenAllowed(){
        return false;
    }
    isThreadAllowed(){
        return false;
    }

    createContribution(rodiAPI, dataModel){
        return new Drawing_PluginProgramNodeContribution(rodiAPI, dataModel);
    }

}

module.exports = Drawing_PluginProgramNodeService;
