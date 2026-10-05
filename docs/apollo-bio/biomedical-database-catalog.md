# Apollo-Bio 生物医学数据库与访问目录

最后核查：2026-09-02

本文是 Apollo-Bio 外部知识源的准入与访问目录，不是“数据库大全”，也不表示所列来源已经实现为工具。它回答三个问题：到哪里发现数据库、同类任务优先相信谁、以及怎样在可复现和许可允许的前提下访问。模型可见接口、执行沙箱、框架覆盖、调用方式和回放要求以 [`tool-catalog.md`](tool-catalog.md) 为准。

## 1. 选择标准

“最权威”必须相对于任务判断，不能用流量、论文引用数或 Agent 框架是否接入作为排名。优先级依次为：

1. **一手来源**：由数据产生联盟、法定/公共档案库或稳定的国际机构维护；原始记录有持久 accession。
2. **可追溯版本**：提供 release、归档快照或可保存的返回结果；标识符、基因组版本和本体版本明确。
3. **机器可访问**：优先官方 REST/GraphQL、FTP/HTTPS bulk、对象存储或官方客户端，不抓取网页 HTML。
4. **科学治理**：有提交/策展规则、证据等级、更新策略、数据质量说明和可联系的维护团队。
5. **法律可部署**：许可、再分发、商业使用、速率和受控数据边界可被任务绑定明确表达。

发现站点的“收录”只说明可发现，不等于对数据库内容背书。对正式分析，应回到数据库官网、官方 API 文档和发布说明核验。

## 2. 数据库发现与注册中心

| 入口 | 适合用途 | 访问方式 | 如何解释其权威性 |
| --- | --- | --- | --- |
| [Global Core Biodata Resources](https://www.globalbiodata.org/what-we-do/global-core-biodata-resources/list-of-current-global-core-biodata-resources/) | 找全球范围、对生命科学长期基础设施具有关键意义的资源 | 经评审的当前清单；[Global Biodata Resource Inventory](https://www.globalbiodata.org/what-we-do/global-inventory/) 可用于更广发现 | 全球资助机构联盟按长期重要性、治理、生命周期和开放复用遴选；应作为最高优先级白名单之一 |
| [ELIXIR Core Data Resources / Deposition Databases](https://elixir-europe.org/platforms/data/core-data-resources) | 找欧洲生命科学核心资源和推荐投稿库 | 网页清单；按领域进入各资源官网 | 有科学质量、服务质量、治理、法律与影响等正式遴选指标；适合做首轮白名单 |
| [FAIRsharing](https://fairsharing.org/) | 联合搜索数据库、标准和数据政策 | [站内检索](https://fairsharing.gitbook.io/fairsharing/how-to/searching-and-browsing/search)、[REST/OAI/JSON-LD](https://fairsharing.gitbook.io/fairsharing/programmatic-access/fairsharing-rest-api) | 适合检查标准、政策和关系；REST 需要账户，目录元数据采用 CC BY-SA 4.0 |
| [Database Commons](https://ngdc.cncb.ac.cn/databasecommons/) | 按类别发现全球生物数据库 | 网页检索和数据库详情页 | 由国家基因组科学数据中心维护的领域目录；被收录不等于经过 Apollo 准入 |
| [re3data](https://www.re3data.org/) | 寻找研究数据仓库、认证、访问和许可信息 | 网页过滤；[v4 REST/OpenSearch API](https://www.re3data.org/api/doc/) | 跨学科仓库注册中心，记录由编辑委员会策展，目录元数据 CC0；适合寻找存放地点而非生物学结论 |
| [Identifiers.org Registry](https://registry.identifiers.org/) | 解析数据库前缀、持久标识符和镜像 | compact ID resolver；[Registry/Resolution API](https://docs.identifiers.org/pages/api.html) | 是标识符解析和命名空间层，不替代记录的原始数据库 |
| [Nucleic Acids Research Database Issue](https://academic.oup.com/nar/pages/database_issue) | 发现新数据库并阅读数据库论文 | 年度专题和文献检索 | 是高价值文献入口，不是实时注册中心，也不自动保证长期维护或开放许可 |

推荐发现顺序：`GCBR/ELIXIR/FAIRsharing → 领域官方库 → Identifiers.org 校验 ID → release/许可/API 文档`。找不到专门领域仓库时，再使用 re3data；不要因搜索引擎排名直接准入。

## 3. 首选权威数据源

下表中的“首选”表示该用途下应优先核验的官方来源，不意味着它覆盖所有物种、疾病或数据类型。

### 3.1 序列、表达和基础参考

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/) | 已发表功能基因组与表达研究、series/sample/platform 元数据 | 网页、[GEO 下载/程序化访问说明](https://www.ncbi.nlm.nih.gov/geo/info/)、FTP；元数据可经 [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/home/develop/api/) | 保存 GSE/GSM/GPL accession、SOFT/MINiML 或补充文件清单、检索式、下载时间和文件摘要；GEO 元数据不能替代 SRA 原始 reads |
| [NCBI SRA](https://www.ncbi.nlm.nih.gov/sra/) / [ENA](https://www.ebi.ac.uk/ena/browser/) | 原始测序 reads 和 INSDC accession | [SRA Toolkit/云下载](https://www.ncbi.nlm.nih.gov/sra/docs/sradownload/)；[ENA Portal API](https://www.ebi.ac.uk/ena/portal/api/) 与 FTP/HTTPS | 以 BioProject/BioSample/Run accession 和文件 checksum 绑定；大型数据使用 manifest/bulk，不逐页抓取 |
| [Ensembl](https://www.ensembl.org/) | 基因、转录本、同源、变异后果与坐标映射 | [REST API](https://rest.ensembl.org/)、[FTP/download](https://www.ensembl.org/info/data/ftp/index.html) | 固定 Ensembl release、物种、assembly 和 stable ID version；批量任务优先 release 文件而非实时逐条查询 |
| [GENCODE](https://www.gencodegenes.org/) | 人/鼠高质量基因注释 | [版本化下载](https://www.gencodegenes.org/pages/data_format.html) 与 FTP | 保存 GENCODE release、GRCh37/GRCh38/GRCm39 等 assembly、GTF/FASTA checksum |
| [UniProt](https://www.uniprot.org/) | 蛋白序列、功能注释、reviewed Swiss-Prot 记录 | [REST API](https://www.uniprot.org/help/api)、FTP/bulk | 显式区分 reviewed 与 unreviewed；记录 UniProt release，批量分析优先下载快照 |
| [InterPro](https://www.ebi.ac.uk/interpro/) | 蛋白家族、结构域和签名整合 | [REST API](https://www.ebi.ac.uk/interpro/api/) 与 bulk download | 保存 InterPro release、成员数据库版本和命中的蛋白 ID 空间 |
| [RCSB PDB](https://www.rcsb.org/) | 实验测定的三维结构 | [Data/Search/ModelServer APIs](https://www.rcsb.org/docs/programmatic-access/web-apis-overview)、[文件下载/快照](https://www.rcsb.org/docs/programmatic-access/file-download-services) | 固定 PDB ID、assembly/model、修订日期和结构文件摘要；实验结构与预测结构不可混为同一证据等级 |
| [AlphaFold DB](https://alphafold.ebi.ac.uk/) | 蛋白结构预测及置信度 | [API](https://alphafold.ebi.ac.uk/api-docs)、download/FTP/cloud | 保存数据库版本、UniProt accession、模型文件和 pLDDT/PAE；不得把预测结构表述为实验验证 |

### 3.2 单细胞、组织和功能基因组图谱

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [CELLxGENE Census](https://cellxgene.cziscience.com/census) | 可查询、统一注释的单细胞表达语料和参考映射 | [Python/SOMA API](https://chanzuckerberg.github.io/cellxgene-census/python-api.html)、H5AD 下载 | 使用明确 Census version；保存 `obs`/`var` 过滤式、measurement、organism、feature ID 和返回对象摘要 |
| [Human Cell Atlas Data Portal](https://data.humancellatlas.org/) | HCA 项目、原始/处理数据和项目元数据 | [Data Browser APIs](https://data.humancellatlas.org/apis)、manifest、Terra Data Repository snapshot | 保存项目 UUID、snapshot、文件清单和访问层；HCA 与 CELLxGENE 的处理/本体标准不同，不能仅凭同名细胞类型合并 |
| [Single Cell Expression Atlas](https://www.ebi.ac.uk/gxa/sc/home) | 策展并统一处理的单细胞研究与表达矩阵 | 网页检索、实验页下载；[方法与流程说明](https://www.ebi.ac.uk/gxa/sc/about.html) | 保存 experiment accession、分析版本、矩阵和注释文件；引用原始研究及 Atlas 再分析版本 |
| [GTEx Portal](https://gtexportal.org/home/) | 正常组织表达、eQTL/sQTL 和组织特异性 | [REST API](https://gtexportal.org/api/v2/redoc)、门户下载；个体级基因型经 dbGaP 受控访问 | 固定 GTEx release、tissue ontology、genome build；不得通过公开汇总结果推断个体数据 |
| [ENCODE](https://www.encodeproject.org/) | 调控组学、染色质、TF/组蛋白实验与标准化文件 | [REST API](https://www.encodeproject.org/help/rest-api/)、[batch manifest](https://www.encodeproject.org/help/batch-download/) | 保存实验/文件 accession、assembly、pipeline/analysis step、`metadata.tsv` 和文件摘要；API 限 10 GET/s |

### 3.3 通路、功能、本体和相互作用

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [Reactome](https://reactome.org/) | 人工策展反应和通路、跨物种投影 | [Content Service](https://reactome.org/dev/content-service/)、[Analysis Service](https://reactome.org/dev/analysis/)、[版本化下载](https://reactome.org/download-data) | 固定 Reactome release、物种、映射与分析参数；富集必须绑定测量基因 universe |
| [Gene Ontology / QuickGO](https://www.ebi.ac.uk/QuickGO/) | GO 术语、层级、注释和证据代码 | [QuickGO REST](https://www.ebi.ac.uk/QuickGO/api/index.html)、GO/GOA bulk | 保存 ontology/annotation release、taxon、证据代码、qualifier；不要把 IEA 与实验支持注释混成同一证据级别 |
| [KEGG](https://www.kegg.jp/) | 通路、反应、化合物和跨库映射 | [KEGG REST API](https://www.kegg.jp/kegg/rest/)、经许可的 FTP/KGML | REST 仅供学术用户的学术用途且限 3 req/s；[非学术使用和服务部署需相应许可](https://www.kegg.jp/kegg/legal.html)。默认不镜像、不再分发、不抓 pathway 网页 |
| [WikiPathways](https://www.wikipathways.org/) | 社区策展且可开放复用的通路 | [REST](https://webservice.wikipathways.org/)、[SPARQL](https://sparql.wikipathways.org/)、[bulk releases](https://data.wikipathways.org/current/) | 固定 release、物种、pathway revision 和 GPML/RDF 文件摘要；适合补充 Reactome/KEGG 而非自动替换 |
| [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/) | GSEA 标准基因集集合 | 注册后下载/API（按官网许可） | 固定 MSigDB version、collection/subcollection、物种与 ID 类型；各集合来源和再分发条件需单独核验 |
| [STRING](https://string-db.org/) | 蛋白功能关联网络 | [REST 与 bulk download](https://string-db.org/cgi/access) | 小查询用 REST，大规模用版本化下载；保存 species、score channel、阈值和版本，禁止 screen scraping |
| [BioGRID](https://thebiogrid.org/) / [IntAct](https://www.ebi.ac.uk/intact/) | 实验相互作用和文献策展证据 | [BioGRID REST](https://wiki.thebiogrid.org/doku.php/biogridrest)（申请 key）/ bulk；[IntAct web service/FTP/PSICQUIC](https://www.ebi.ac.uk/intact/documentation/user-guide) | 保留实验系统、publication、interaction accession、版本与证据类型；数据库中的 interaction 不等于在目标细胞中活跃 |

### 3.4 人类遗传、疾病、靶点和肿瘤

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) | 临床变异解释、submitter 与 review status | [E-utilities 与下载](https://www.ncbi.nlm.nih.gov/clinvar/docs/access/)、[XML/VCF/TSV](https://www.ncbi.nlm.nih.gov/clinvar/docs/downloads/) | 固定 assembly、release/date 和 representation；临床意义必须连同 review status、条件和冲突解释返回 |
| [gnomAD](https://gnomad.broadinstitute.org/) | 群体等位基因频率、constraint 和过滤 | browser/GraphQL；[版本化公开下载与云数据](https://gnomad.broadinstitute.org/downloads) | 固定 gnomAD release、dataset、genome build、population 和过滤状态；频率缺失不等于致病 |
| [GWAS Catalog](https://www.ebi.ac.uk/gwas/) | 人工策展 GWAS associations 与 summary statistics | [REST v2](https://www.ebi.ac.uk/gwas/rest/api/v2/docs)、FTP/download | 保存 GCST/GCSTudy accession、trait ontology、ancestry、build、release date；系统查询优先 bulk summary statistics |
| [PGS Catalog](https://www.pgscatalog.org/) | 已发表多基因评分、权重、样本与性能 | [REST metadata](https://www.pgscatalog.org/rest/)、[FTP/metadata/scoring files](https://www.pgscatalog.org/downloads/)、`pgscatalog_utils`/`pgsc_calc` | REST 不分发全部 variants，权重从 scoring file 获取；保存 PGS ID、release、build、ancestry、harmonization 和性能样本 |
| [OmicsPred](https://www.omicspred.org/) | 转录组、蛋白组、代谢组等分子性状的遗传预测模型、验证与 PheWAS | [REST/OpenAPI](https://rest.omicspred.org/)、[模型与元数据下载](https://www.omicspred.org/downloads)、[数据模型说明](https://www.omicspred.org/docs) | 见第 4 节；它是预测模型仓库，不是原始 omics 数据归档 |
| [Open Targets Platform](https://platform.opentargets.org/) | target-disease evidence、tractability、药物和遗传证据整合 | [GraphQL](https://platform-docs.opentargets.org/data-access/graphql-api)、[bulk/BigQuery](https://platform-docs.opentargets.org/data-access)；另有官方 MCP | 单实体查询可用 GraphQL，系统分析用 release snapshot；保留每条 evidence 的原始来源和评分，不把聚合分数当因果结论 |
| [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/) | TCGA/TARGET 等癌症组学、临床和文件索引 | [REST API](https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/)、manifest 与 GDC Data Transfer Tool | 公开与受控文件分流；保存 project/case/file UUID、data release、workflow 和 manifest，token 不进入模型上下文 |
| [cBioPortal](https://www.cbioportal.org/) | 多癌种队列的突变、拷贝数、表达和临床探索 | [REST API/客户端与数据下载](https://docs.cbioportal.org/web-api-and-clients/)；另有官方 MCP | 固定 study ID、data version 和 gene panel；用于探索/汇总，不取代 GDC/原始研究的受控数据与处理 provenance |

### 3.5 扰动、药物和分子表型

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [CLUE / Connectivity Map](https://clue.io/) | LINCS L1000 扰动 signatures 和药物/基因连接 | [开发者资源/API](https://clue.io/developer-resources)、账户与 API key、获准数据下载 | 遵守学术/非营利和再分发条款；固定数据 release、signature ID、细胞系、剂量、时间和 level，不泄露 key |
| [DepMap](https://depmap.org/portal/) | 癌细胞系 CRISPR dependency、表达和药敏 | release downloads；[实验性 API](https://depmap.org/portal/api/) | 评分运行优先冻结季度 release 文件；API 标注为 experimental，不作为精确回放的唯一来源 |
| [ChEMBL](https://www.ebi.ac.uk/chembl/) | 策展生物活性、靶点、化合物和 assay | [REST API](https://www.ebi.ac.uk/chembl/api/data/docs)、[数据库下载](https://chembl.gitbook.io/chembl-interface-documentation/downloads) | 固定 ChEMBL release、标准化关系/单位、assay type 和 confidence；大规模查询用 release snapshot |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/) | 化合物、substance、bioassay 和标识符解析 | [PUG REST/PUG View/批量访问](https://pubchem.ncbi.nlm.nih.gov/docs/programmatic-access) | 小查询遵守动态速率限制，大任务用 PubChem bulk；区分 CID、SID、AID，保存请求和 release/date |

### 3.6 蛋白组、代谢组和微生物组归档

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [PRIDE Archive](https://www.ebi.ac.uk/pride/archive/) | 质谱蛋白组项目、原始文件和鉴定结果 | [Archive REST API](https://www.ebi.ac.uk/pride/ws/archive/v2/docs/api-guide.html)、FTP/HTTPS | 保存 PXD accession、project version、文件类别和 checksum；不同搜索引擎结果需保留其参数和数据库版本 |
| [MetaboLights](https://www.ebi.ac.uk/metabolights/) | 代谢组研究与 ISA-Tab 元数据 | [公开 study/FTP 下载](https://www.ebi.ac.uk/metabolights/download)、web service | 保存 MTBLS accession、study revision、ISA-Tab 和原始/派生文件摘要 |
| [Metabolomics Workbench](https://www.metabolomicsworkbench.org/) | 代谢组 study、metabolite 和谱图数据 | 网页、[REST API](https://www.metabolomicsworkbench.org/tools/MWRestAPIv1.0.pdf) 与 bulk files | 保存 study ID、analysis ID、数据版本、单位和平台；跨研究合并前核对代谢物 ID 与定量层级 |
| [GNPS / GNPS2](https://gnps2.org/) | 公共质谱库、分子网络和社区任务 | [API/任务与数据访问文档](https://ccms-ucsd.github.io/GNPSDocumentation/api/)、MassIVE 文件访问 | 保存 dataset/task/library version、参数和谱图库版本；网页可视化不是可回放产物 |
| [MGnify](https://www.ebi.ac.uk/metagenomics/) | 微生物组研究、装配、注释和分析结果 | [REST API v2](https://www.ebi.ac.uk/metagenomics/api/v2)、ENA/FTP 下载 | 保存 MGYS/MGYA accession、pipeline version、biome、assembly 和 reference database versions；私有数据需要授权 token |

### 3.7 文献和证据定位

| 数据源 | 首选用途 | 官方访问方法 | 接入与可复现要求 |
| --- | --- | --- | --- |
| [PubMed / PMC](https://pubmed.ncbi.nlm.nih.gov/) | 生物医学文献元数据、摘要和合法开放全文 | [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25497/)、PMC OA/bulk | 保存 PMID/PMCID、检索式、日期和版本；未带 API key 时 3 req/s、带 key 时通常 10 req/s；全文版权不能由“可检索”推导为“可再分发” |
| [Europe PMC](https://europepmc.org/) | 文献、grant、citation、开放全文和注释整合 | [REST/SOAP/Annotations APIs](https://europepmc.org/RestfulWebService)、bulk/open-access subsets | 保存查询、cursor、日期、PMID/PMCID/DOI 和全文许可；二手知识图谱结果应回链原文 |

## 4. OmicsPred：建议的专门接入方式

[OmicsPred](https://www.omicspred.org/) 集中收录多组学分子性状的遗传预测模型、独立验证、性能指标和 PheWAS。它与相邻资源互补：

- [PGS Catalog](https://www.pgscatalog.org/) 侧重已发表疾病/性状多基因评分及其标准权重文件；
- [PredictDB](https://predictdb.org/) 侧重 PrediXcan/MetaXcan 家族可直接使用的表达及其他分子性状模型；
- OmicsPred 对多组学预测模型做统一索引和评估，并提供兼容 `pgsc_calc` 的评分文件及兼容 MetaXcan/PredictDB 的 SQLite/covariance 文件。

因此不能三选一：模型发现优先 OmicsPred，标准 PGS 复核 PGS Catalog，PrediXcan 执行兼容性和原始模型说明再核对 PredictDB/模型论文。

### 4.1 访问面

| 目的 | 方法 | Apollo 规则 |
| --- | --- | --- |
| 搜索模型、trait、dataset、cohort、sample、performance、PheWAS | [REST/OpenAPI](https://rest.omicspred.org/) | 只返回有界元数据；保存完整请求、分页、HTTP 状态、响应摘要和获取时间 |
| 下载遗传评分权重 | [Downloads](https://www.omicspred.org/downloads) 中 harmonized GRCh38 tab-delimited files | 计算前冻结文件、记录 OPGS ID、genome build、allele harmonization 和 SHA-256；用 task-bound `pgsc_calc` worker 执行 |
| 下载 MetaXcan 模型 | Downloads 中 PredictDB-compatible SQLite 和 covariance files | SQLite 与 covariance 必须成对绑定，并保存模型来源、tissue/trait、训练 ancestry 和摘要 |
| 下载全局元数据和验证结果 | Excel/CSV metadata、validation、variant、GWAS/PheWAS files | 先保存原文件，再规范化为内部表；原始文件仍是 provenance authority |
| 核对外部数据库版本 | FAQ 指定的 [`/api/external_source/all`](https://rest.omicspred.org/api/external_source/all) | 将 Ensembl/UniProt/ChEBI/Reactome 等外部版本写入 snapshot manifest，不只记录 OmicsPred 自身日期 |

### 4.2 每个模型必须记录

- OmicsPred 的 OPGS/OPD、molecular trait、platform、tissue、publication 和 phenotype ID；
- genome build、variant/allele harmonization、训练 cohort、训练与验证 ancestry、sample size；
- 算法、性能指标、独立验证、PheWAS 结果及其统计口径；
- 权重、covariance、元数据文件 URL、获取时间、内容 SHA-256 和外部来源版本；
- 使用条款和再分发结论。官网说明 genetic scores 为 CC BY，但外链数据、论文附件和上游来源仍需逐项核验。

模型可下载不代表能泛化。Apollo 的结果必须显示 ancestry/tissue/assay 匹配和外部验证，不允许只凭最高性能指标自动选模型。

## 5. 访问类别与 Apollo 运行策略

| 类别 | 适用场景 | 运行策略 |
| --- | --- | --- |
| 官方 REST/GraphQL | 搜索、解析 accession、获取少量最新元数据 | 可用于探索；正式 scored run 保存 query、响应、header 中版本/速率信息和摘要。实时返回只能称“captured”，不能称精确 snapshot replay |
| FTP/HTTPS/object-store bulk | 队列分析、全库过滤、稳定 benchmark | 首选。由协调器下载并写入 content-addressed artifact store；任务绑定 release、文件清单、checksum 和 license disposition |
| 官方 SDK/CLI | SRA、PGS、GDC 等有规范客户端的批量传输/计算 | 固定工具版本和参数，在 pinned worker 内执行；客户端不是数据版本本身 |
| 账户/API key | FAIRsharing、BioGRID、CLUE 等 | key 只由 secret manager/协调器注入；不得进入 prompt、轨迹、artifact 或日志 |
| 受控人类数据 | dbGaP、EGA、GDC controlled、GTEx 个体级数据 | 只有明确 Data Access Committee 授权的隔离 worker 可访问；默认不进入通用 Agent catalog，也不复制到普通 artifact store |
| 许可限制资源 | KEGG、MSigDB 部分集合、OMIM、DrugBank 等 | 在 task binding 中显式记录用途、部署方式、缓存/再分发许可和到期条件；未完成法律审查即 `license_denied`，不自动降级为网页抓取 |
| MCP 端点 | Open Targets、cBioPortal 等提供的自然语言/工具入口 | 适合交互式发现；MCP 只是传输层，不是额外权威。正式运行仍要经过 Apollo connector、快照、类型校验和 allowlist |

## 6. 最小 provenance 合同

任何数据库查询或下载进入可发布结果前，至少保留：

```yaml
source_id: "identifiers.org namespace or Apollo canonical source ID"
record_ids: ["stable accessions"]
source_release: "release/version, or null with an explicit reason"
query: "canonicalized request/filter"
endpoint: "official API or download URL"
retrieved_at: "RFC 3339 UTC timestamp"
access_class: "api | bulk | sdk | controlled | licensed"
response_or_file_sha256: "content digest"
schema_version: "API/file schema when available"
license_disposition: "approved | attribution_required | restricted | denied"
snapshot_artifact_id: "content-addressed Apollo artifact"
```

连接器还必须区分以下结果：`no_match`、`source_unavailable`、`rate_limited`、`auth_required`、`license_denied`、`schema_changed` 和 `snapshot_missing`。网络失败、权限失败或 schema 漂移不能伪装成生物学上的空结果。

## 7. 建议接入顺序

1. **P0 标识与基础证据**：Identifiers.org、Ensembl/GENCODE、UniProt、PubMed/Europe PMC、Reactome/GO。
2. **P0 数据集发现**：GEO/SRA/ENA、CELLxGENE Census/HCA、OmicsPred/PGS Catalog；先实现 metadata search 与 accession resolve，再实现 bulk artifact fetch。
3. **P1 变异和靶点**：ClinVar、gnomAD、GWAS Catalog、Open Targets；要求 evidence-level 输出和 release snapshot。
4. **P1 扰动和肿瘤**：ENCODE、CLUE、DepMap、GDC、cBioPortal；先处理 access control、gene panel、dose/time 和 pipeline provenance。
5. **P2 结构、药物和其他 omics**：PDB/AlphaFold DB、ChEMBL/PubChem、PRIDE、MetaboLights、MGnify。

准入验收不是“能返回结果”。每个 connector 需要一个成功 fixture、一个真实空结果、一个速率/服务失败、一个许可或授权失败、一个 schema/release 漂移测试，以及一次从冻结 artifact 的离线回放。

## 8. 范围与已知风险

- 本目录优先人类/哺乳动物、生物医学和当前 Apollo-Bio 场景；植物、生态、农业、微生物分类和医学影像需要后续按任务扩展。
- API、许可、速率和服务地址会变化；本页的核查日期不是长期保证，准入时仍需重新阅读官网条款。
- “数据库记录”“统计关联”“预测模型”“实验结构”和“临床解释”是不同证据类型，Agent 输出必须保留这种区分。
- 本页没有授权新增生产依赖、下载受控数据、镜像许可数据库或向外部服务提交私有样本。
