const path=require('path');
const {pathToFileURL}=require('url');
const {chromium}=require('playwright');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1080,height:780}}),err=[];
 page.on('pageerror',e=>err.push(String(e)));
 await page.goto(pathToFileURL(path.resolve('docs/coaster-video-only.html')).href);
 const visible=()=>page.locator('canvas').evaluate(c=>{
   const v=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
   let n=0;for(let i=3;i<v.length;i+=4)if(v[i])n++;return n});
 if(await visible()<150)throw Error('trajectory canvas empty');
 await page.click('#later');if(parseFloat(await page.inputValue('#time'))<8)throw Error('reobservation selector failed');
 await page.click('#earlier');await page.check('#old');await page.click('#above');await page.click('#reset');
 await page.click('#play');await page.waitForTimeout(180);await page.click('#play');
 await page.selectOption('#mode','scene');if(await visible()<200)throw Error('scene canvas empty');
 await page.uncheck('#pts');await page.check('#pts');await page.click('#side');
 await page.setViewportSize({width:390,height:740});await page.waitForTimeout(100);
 if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('mobile overflow');
 await browser.close();if(err.length)throw Error(err.join('\n'));console.log('Verified both views, playback, examples, orbit presets and mobile layout.');
})().catch(e=>{console.error(String(e));process.exit(1)});
