// 给 Windows 程序换图标和版本信息：node exe.mjs 原文件 新文件 图标 名称 版本 标识
import fs from "node:fs";
import * as R from "resedit";

const [, , from, to, icon, name, version, id] = process.argv, LANG = { lang: 0x0409, codepage: 1200 };
const exe = R.NtExecutable.from(fs.readFileSync(from)), res = R.NtExecutableResource.from(exe);
const ico = R.Data.IconFile.from(fs.readFileSync(icon)).icons.map((x) => x.data);
for (const g of R.Resource.IconGroupEntry.fromEntries(res.entries)) R.Resource.IconGroupEntry.replaceIconsForResource(res.entries, g.id, g.lang, ico);
const v = R.Resource.VersionInfo.fromEntries(res.entries)[0], n = [...version.split(".").map(Number), 0, 0, 0].slice(0, 4);
v.setFileVersion(...n, LANG.lang); v.setProductVersion(...n, LANG.lang);
for (const l of v.getAllLanguagesForStringValues()) {
  v.removeStringValue(l, "SquirrelAwareVersion", true);
  v.setStringValues(l, { FileDescription: name, ProductName: name, CompanyName: name, InternalName: name, OriginalFilename: to.split(/[\\/]/).pop(), LegalCopyright: "计算由 OpenFOAM、CalculiX、Gmsh 完成", FileVersion: version, ProductVersion: version });
}
v.outputToResourceEntries(res.entries);
res.outputResource(exe);
fs.writeFileSync(to, Buffer.from(exe.generate()));
console.log(`${name} ${version}（${id}）：图标 ${ico.length} 个尺寸`);
