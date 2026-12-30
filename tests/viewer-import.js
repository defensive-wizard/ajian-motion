// Run the bundled upload handler against local files without WebGL or a character.
const fs = require('fs'), assert = require('assert')
const studio = fs.readFileSync('viewer/studio.js','utf8')
const code = studio.slice(studio.indexOf("$('motionFile').onchange="), studio.indexOf("$('save').onclick="))
const input = {}
let assigned
Function('$','assign','notify','tr',code)(() => input, entry => assigned=entry,
    message => {throw Error(message)}, text => text)
async function check(){
    for (const name of process.argv.slice(2)){
        const file = {name, size:fs.statSync(name).size, text:() => fs.readFileSync(name,'utf8')}
        assigned = null
        await input.onchange({target:{files:[file]}})
        assert.deepStrictEqual(assigned.track.poses, JSON.parse(file.text()).poses)
        console.log('Viewer import passed',name)
    }
}
check().catch(error => {console.error(error);process.exitCode=1})
