"""
生成示例文档并构建知识库
一次性脚本：生成 5 份企业文档 + 自动索引到 ChromaDB
"""
import json
import subprocess
from pathlib import Path


def generate_sample_documents(data_dir: Path):
    """生成 5 份示例企业文档"""

    # 1. 员工手册 (DOCX)
    generate_employee_handbook(data_dir)

    # 2. 考勤制度 (PDF)
    generate_attendance_policy(data_dir)

    # 3. 报销流程 (Markdown)
    generate_reimbursement_guide(data_dir)

    # 4. IT 运维指南 (TXT)
    generate_it_troubleshooting(data_dir)

    # 5. 组织架构 (TXT)
    generate_org_structure(data_dir)

    print(f"\n[OK] 示例文档已生成到: {data_dir / 'synthetic'}")


def generate_employee_handbook(data_dir: Path):
    """生成员工手册 (DOCX)"""
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    doc.add_heading("员工手册", level=0)

    doc.add_heading("第一章 公司概况", level=1)
    doc.add_paragraph("本公司成立于2015年，是一家专注于人工智能和企业服务的高新技术公司。公司总部位于北京，在上海、深圳设有研发中心。现有员工500余人，其中技术人员占比60%。")
    doc.add_paragraph("公司愿景：让AI赋能每一位职场人。公司使命：通过技术创新提升企业运营效率。")

    doc.add_heading("第二章 组织架构", level=1)
    doc.add_paragraph("公司设有以下部门：人力资源部（HR）、财务部（Finance）、技术研发部（Engineering）、信息技术部（IT）、市场营销部（Marketing）、运营管理部（Operations）。")
    doc.add_paragraph("各部门职责：HR负责人事招聘、培训、绩效考核；Finance负责财务核算、预算管理、报销审核；Engineering负责产品研发和技术攻关；IT负责基础设施、网络安全、技术支持。")

    doc.add_heading("第三章 员工行为准则", level=1)
    doc.add_paragraph("1. 遵守公司各项规章制度，维护公司形象和利益。")
    doc.add_paragraph("2. 尊重同事，团结协作，不得歧视、骚扰他人。")
    doc.add_paragraph("3. 保守公司商业秘密，未经授权不得对外披露客户数据、技术文档、财务信息。")
    doc.add_paragraph("4. 合理使用公司资源，办公电脑仅限工作用途，不得安装盗版软件。")

    doc.add_heading("第四章 培训与发展", level=1)
    doc.add_paragraph("公司为每位员工提供年度培训计划，包括新员工入职培训、专业技能提升、管理能力发展等课程。员工每年享有不少于40学时的带薪培训时间。")
    doc.add_paragraph("公司内部设有导师制度，每位新员工入职后将分配一名资深员工作为导师，帮助其快速融入团队。")

    doc.add_heading("第五章 绩效考核", level=1)
    doc.add_paragraph("公司实行季度绩效考核制度，考核维度包括：工作目标完成情况（60%）、团队协作能力（20%）、创新能力（10%）、学习态度（10%）。")
    doc.add_paragraph("绩效等级分为：S（卓越，前10%）、A（优秀，前30%）、B（良好）、C（待改进）、D（不合格）。连续两次获得S级的员工可获得晋升提名资格。")

    doc.add_heading("第六章 福利待遇", level=1)
    doc.add_paragraph("1. 五险一金：按法定基数全额缴纳。")
    doc.add_paragraph("2. 带薪年假：入职第一年10天，每满一年增加1天，最多15天。")
    doc.add_paragraph("3. 节日福利：春节、中秋等传统节日发放节日礼金或礼品。")
    doc.add_paragraph("4. 健康体检：每年组织一次全员免费体检。")
    doc.add_paragraph("5. 下午茶：每周提供三次免费下午茶点心。")
    doc.add_paragraph("6. 团建活动：每季度组织一次部门团建，每年一次公司级年会。")

    out = data_dir / "synthetic" / "employee_handbook.docx"
    doc.save(str(out))
    print(f"  [OK] {out}")


def generate_attendance_policy(data_dir: Path):
    """生成考勤制度 (PDF via markdown conversion)"""
    # 先用 Markdown 生成内容，然后用 pdfplumber 的解析能力
    # 这里我们生成一个 markdown 文件，然后在 build 时可以用 pdf 转换器
    # 但为了演示方便，先生成 txt，UI 里会处理
    md_content = """# 考勤管理制度

## 一、工作时间

公司实行标准工时制度：
- **正常工作时间**：上午 9:00 - 下午 18:00
- **午休时间**：12:00 - 13:30（1.5小时）
- **每周工作天数**：5天（周一至周五）
- **每日工作时长**：8小时（不含午休）

## 二、打卡规定

- 员工上下班均需通过公司考勤系统（钉钉/企业微信）打卡
- 忘记打卡需在当日下班后2小时内补卡，每月补卡次数不超过3次
- 逾期未补卡视为迟到或早退

## 三、迟到与早退

- **迟到**：上班时间后15分钟内到岗为迟到，扣减当日绩效分0.5分
- **严重迟到**：迟到超过15分钟不足1小时的，按事假半天计算
- **早退**：未到下班时间提前离岗视为早退，处理标准同迟到
- 月度累计迟到/早退超过5次的，给予书面警告

## 四、请假类型及流程

### 1. 年假
- 入职满1年享受5天带薪年假，每多工作1年增加1天，最高15天
- 年假需提前3天通过OA系统申请，经直属主管审批
- 年假当年有效，不跨年结转

### 2. 事假
- 因私事需请假的，可申请事假
- 事假为无薪假，需提前1天申请
- 单次事假不超过3天，年度累计不超过10天

### 3. 病假
- 因病无法上班的，可申请病假
- 需提供二级以上医院开具的诊断证明
- 病假为带薪假，按月工资60%发放病假工资
- 急诊可事后补交证明

### 4. 婚假
- 符合法定结婚条件的员工享受婚假3天
- 晚婚（男25周岁/女23周岁以上）增加7天
- 需在领取结婚证后6个月内申请

### 5. 产假
- 女员工享受产假98天（符合国家规定）
- 难产增加15天，多胞胎每多生育一个婴儿增加15天
- 男员工享受陪产假7天

### 6. 丧假
- 直系亲属（父母、配偶、子女）去世，享受丧假3天
- 旁系亲属（祖父母、外祖父母）去世，享受丧假1天

### 请假审批权限
- 3天及以下：直属主管审批
- 3天以上：直属主管审核 + 部门负责人审批
- 部门负责人请假：总经理审批

## 五、加班规定

- 加班需提前通过OA系统申请，经主管批准后方可生效
- 工作日加班：可选择调休或支付加班费（1.5倍时薪）
- 周末加班：优先安排调休，无法调休的支付加班费（2倍时薪）
- 法定节假日加班：支付加班费（3倍时薪）
- 每月加班不超过36小时

## 六、出差管理

- 出差需填写出差申请单，注明目的地、事由、时间安排
- 交通标准：高铁二等座/飞机经济舱（总经理批准除外）
- 住宿标准：一线城市400元/天，其他城市300元/天
- 差旅补贴：150元/天（包干制，凭票报销不适用）
"""
    out = data_dir / "synthetic" / "attendance_policy.md"
    out.write_text(md_content, encoding="utf-8")
    print(f"  [OK] {out}")


def generate_reimbursement_guide(data_dir: Path):
    """生成报销流程 (Markdown)"""
    md_content = """# 财务报销流程指南

## 一、报销范围

以下费用可申请报销：
1. **差旅费**：交通费（飞机、高铁、出租车等）、住宿费
2. **业务招待费**：客户用餐、商务礼品（需事前审批）
3. **办公用品费**：日常办公耗材、打印复印
4. **培训费**：与工作相关的培训课程、会议注册费
5. **通讯费**：因公产生的手机话费（限额200元/月）
6. **其他**：经部门负责人批准的其他费用

## 二、报销标准

| 费用类型 | 标准 | 备注 |
|---------|------|------|
| 市内交通 | 实报实销 | 打车需50元以上附行程说明 |
| 餐饮补贴 | 工作日100元/天，出差150元/天 | 含业务招待 |
| 住宿费 | 一线城市400元/天，其他300元/天 | 超标自理 |
| 办公用品 | 单次≤500元 | 超出需采购审批 |
| 通讯费 | ≤200元/月 | 需提供话费账单 |

## 三、报销流程

1. **整理票据**：将所有发票按类别整理，确保发票抬头为公司全称，税号正确
2. **填写报销单**：登录OA系统，选择"费用报销"，填写报销明细
3. **直属主管审批**：主管审核费用合理性和真实性
4. **财务部审核**：财务人员核对发票、标准、预算
5. **打款**：审核通过后5个工作日内打入员工工资卡

## 四、发票要求

- 必须是正规税务发票（增值税专用/普通发票）
- 发票抬头：公司全称，不得为个人姓名
- 税号：91110000XXXXXXXXXX（示例）
- 发票内容应与实际消费一致，不得虚开发票
- 电子发票需提供PDF原件，不得重复报销

## 五、审批时限

- 常规报销：提交后5个工作日内完成审批打款
- 加急报销：标注"加急"，2个工作日内完成
- 逾期处理：超过10个工作日未处理的，系统自动提醒审批人

## 六、注意事项

1. 当月费用应在次月15日前报销，跨月不予报销（特殊情况除外）
2. 同一笔费用不得重复报销
3. 业务招待费需事前填写《招待申请单》，注明招待对象、人数、预算
4. 差旅费需在出差回来后15天内报销
5. 虚假报销一经查实，给予警告处分并追回款项
"""
    out = data_dir / "synthetic" / "reimbursement_guide.md"
    out.write_text(md_content, encoding="utf-8")
    print(f"  [OK] {out}")


def generate_it_troubleshooting(data_dir: Path):
    """生成 IT 运维指南 (TXT)"""
    content = """IT 运维与技术支持指南

=== 一、网络问题 ===

1. 公司 Wi-Fi
   - 无线网络名称：CorpWiFi_Office
   - 密码：请联系 IT 部门获取（员工入职时自动配置）
   - 访客网络：CorpWiFi_Guest（仅限访客使用，网速限制 10Mbps）

2. VPN 连接
   - 远程办公需通过 VPN 接入内网
   - 下载地址：内网门户 -> 软件下载 -> VPN Client
   - 账号：工号@company.com，初始密码见入职邮件
   - 如遇连接问题，请尝试切换协议（IKEv2 / SSTP）

3. 常见网络故障排查
   - 无法上网：检查网线/Wi-Fi连接 -> 重启网卡 -> 联系 IT
   - 网速慢：可能是带宽占用过高，高峰时段（9:30-10:30）可能出现
   - DNS 解析失败：手动设置 DNS 为 8.8.8.8 或 114.114.114.114

=== 二、电脑故障 ===

1. 蓝屏/死机
   - 记录蓝屏错误代码（如 CRITICAL_PROCESS_DIED）
   - 重启后检查最近安装的软件和驱动
   - 联系 IT 远程协助（分机 8001）

2. 电脑运行缓慢
   - 清理磁盘空间（C盘保留至少 20GB 空闲）
   - 关闭不必要的开机自启程序
   - 重启电脑（可解决 80% 的性能问题）

3. 软件安装
   - 标准软件（Office、Chrome、钉钉等）可自行通过内网软件中心安装
   - 特殊软件需提交 IT 申请，审批后由 IT 统一安装
   - 严禁安装盗版软件和游戏

=== 三、账号管理 ===

1. 密码策略
   - 密码长度不少于 8 位，包含大小写字母和数字
   - 每 90 天更换一次密码
   - 不得使用最近 3 次使用过的密码

2. 密码重置
   - 自助重置：访问内网门户 -> 账号服务 -> 密码重置
   - 联系 IT：分机 8001 或发送邮件至 it-support@company.com

3. MFA 双因素认证
   - 所有员工必须启用 MFA
   - 推荐使用 Microsoft Authenticator 或公司自研 MFA App
   - 备用验证码请妥善保管在安全位置

=== 四、软件许可 ===

1. 公司已采购的软件许可清单
   - Microsoft 365 E3（全员）
   - Slack Business（全员）
   - Adobe Creative Cloud（设计团队）
   - JetBrains All Products（研发团队）
   - Zoom Pro（全员）

2. 许可续期
   - 微软/Adobe：每年 1 月续期
   - JetBrains：每年 6 月续期
   - 过期前 IT 会自动通知申请人

=== 五、报修流程 ===

1. P1 - 紧急（影响多人/核心业务）
   - 电话：分机 8001
   - 响应时间：30 分钟内
   - 示例：服务器宕机、全公司断网

2. P2 - 高（影响个人工作）
   - OA 系统提交工单
   - 响应时间：4 小时内
   - 示例：电脑无法开机、邮箱异常

3. P3 - 中（非紧急需求）
   - OA 系统提交工单
   - 响应时间：1 个工作日内
   - 示例：软件安装、账号开通

4. P4 - 低（咨询类）
   - 企业微信群 "IT Support"
   - 响应时间：2 个工作日内
   - 示例：使用咨询、操作指导
"""
    out = data_dir / "synthetic" / "it_troubleshooting.txt"
    out.write_text(content, encoding="utf-8")
    print(f"  [OK] {out}")


def generate_org_structure(data_dir: Path):
    """生成组织架构 (TXT)"""
    content = """公司组织架构

=== 高管团队 ===
- CEO（首席执行官）：张伟
- CTO（首席技术官）：李明
- CFO（首席财务官）：王芳
- COO（首席运营官）：刘洋
- CHRO（首席人力资源官）：陈静

=== 部门列表 ===

1. 人力资源部 (HR)
   - 负责人：陈静（CHRO 兼）
   - 团队：招聘组、薪酬组、培训组、员工关系组
   - 联系电话：8001
   - 邮箱：hr@company.com

2. 财务部 (Finance)
   - 负责人：王芳（CFO）
   - 团队：会计核算组、预算管理组、税务组
   - 联系电话：8002
   - 邮箱：finance@company.com

3. 技术研发部 (Engineering)
   - 负责人：李明（CTO）
   - 团队：前端组、后端组、算法组、QA组、DevOps组
   - 联系电话：8003
   - 邮箱：eng@company.com

4. 信息技术部 (IT)
   - 负责人：赵强
   - 团队：基础设施组、安全组、技术支持组
   - 联系电话：8004
   - 邮箱：it@company.com

5. 市场营销部 (Marketing)
   - 负责人：孙丽
   - 团队：品牌组、数字营销组、渠道组
   - 联系电话：8005
   - 邮箱：marketing@company.com

6. 运营管理部 (Operations)
   - 负责人：周明
   - 团队：客户服务组、行政组、法务组
   - 联系电话：8006
   - 邮箱：ops@company.com

=== 办公地点 ===
- 总部：北京市海淀区中关村科技园区 A座 15层
- 上海研发中心：浦东新区张江高科技园区 B座 8层
- 深圳研发中心：南山区科技园 C座 12层

=== 紧急联系人 ===
- IT 紧急支持：8001（7x24）
- 行政前台：8000（工作日 8:30-18:00）
- 安保值班室：8007（24小时）
"""
    out = data_dir / "synthetic" / "org_structure.txt"
    out.write_text(content, encoding="utf-8")
    print(f"  [OK] {out}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    synthetic_dir = data_dir / "synthetic"
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("生成企业知识库示例文档")
    print("=" * 50)
    generate_sample_documents(data_dir)
    print(f"\n共生成 {len(list(synthetic_dir.iterdir()))} 份示例文档")
    print("\n下一步：运行 python scripts/build_kb.py 构建知识库")
